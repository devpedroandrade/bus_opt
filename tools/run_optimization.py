"""Executa NSGA-II, MOEA/D, SG-NSGA-II e SG-MOEA/D sobre o cenário do bus_opt e compara as fronteiras.

NSGA-II e MOEA/D avaliam 100% das soluções no MATSim; SG-NSGA-II e SG-MOEA/D (prefixo SG-) usam o mesmo
modelo substituto neural e o mesmo orçamento reduzido de simulações reais.

Exemplos de uso:
  1) Teste rápido sem MATSim/Java (--mock), com os 4 algoritmos:
     python tools/run_optimization.py --mock --algo all --pop-size 20 --n-gen 10

  2) Só os algoritmos exatos (--algo exact) ou só os assistidos (--algo sg):
     python tools/run_optimization.py --mock --algo sg --sg-max-evals 60 --sg-beta 0.5

  3) Execução real com MATSim:
     python tools/run_optimization.py --classpath "projeto.jar:libs/*" --algo all --pop-size 40 --n-gen 25
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
from lxml import etree

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]

import extract_link_lengths  # noqa: E402
from decoder import Baseline  # noqa: E402
from evaluator import EvalConfig, Evaluator, load_link_lengths  # noqa: E402
from metrics import reference_front, run_metrics  # noqa: E402
from optimizers import ALGO_GROUPS, ALGO_LABELS, SG_ALGOS, algo_label, expand_algos, run_algorithm  # noqa: E402
from surrogate import run_sg_algorithm  # noqa: E402


class AnalyticalMockRunner:
    """Simulador leve sem Java para validar o fluxo completo antes de rodar o MATSim."""

    def __init__(self, n_agents=500):
        self.n_agents = n_agents

    def __call__(self, config_path, run_dir):
        run_dir = Path(run_dir)
        root = etree.parse(str(run_dir / "transitSchedule.xml")).getroot()
        deps = len(root.findall(".//departure"))
        lines = len(root.findall("transitLine"))
        out = run_dir / "output"
        out.mkdir(parents=True, exist_ok=True)

        avg_wait_min = 4.0 + 350.0 / max(deps, 1)
        wait_s = avg_wait_min * 60.0
        pt_users = max(1, int(round(self.n_agents * min(1.0, 0.72 + 0.04 * lines))))
        score = -45.0 - 0.35 * avg_wait_min - 1.5 * max(0, 7 - lines)

        ev = ['<?xml version="1.0" encoding="utf-8"?>', '<events version="1.0">']
        for i in range(pt_users):
            ev.append(f'<event time="{1000 + i}.0" type="waitingForPt" agent="p{i}" atStop="s1" destinationStop="s2"/>')
            ev.append(f'<event time="{1000 + i + wait_s:.2f}" type="PersonEntersVehicle" person="p{i}" vehicle="b1"/>')
        ev.append("</events>")
        with gzip.open(out / "output_events.xml.gz", "wt", encoding="utf-8") as f:
            f.write("\n".join(ev))

        (out / "scorestats.csv").write_text(
            f"iteration;avg_executed;avg_worst;avg_average;avg_best\n10;{score:.4f};0;0;0\n"
        )
        (run_dir / "matsim.log").write_text("[STM_INFO] seed: n_routes=10 paradas, loading=10 paradas\n")


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenario", default="scenario")
    p.add_argument("--runs", default="runs")
    p.add_argument("--classpath", default="", help="obrigatório sem --mock")
    p.add_argument("--mock", action="store_true", help="usa simulador analítico leve sem Java/MATSim")
    p.add_argument(
        "--algo",
        choices=tuple(ALGO_LABELS) + tuple(ALGO_GROUPS),
        default="exact",
        help="nsga2, moead, sg-nsga2, sg-moead; exact = nsga2+moead; sg = sg-nsga2+sg-moead; all = os 4",
    )
    p.add_argument("--pop-size", type=int, default=20)
    p.add_argument("--n-gen", type=int, default=10)
    p.add_argument("--n-neighbors", type=int, default=15, help="tamanho da vizinhança do MOEA/D e do SG-MOEA/D")
    p.add_argument(
        "--sg-max-evals", "--saea-max-evals", dest="sg_max_evals", type=int, default=None,
        help="orçamento de simulações reais dos algoritmos SG- (padrão: metade de pop-size * n-gen)",
    )
    p.add_argument("--sg-init-evals", type=int, default=None, help="simulações reais da amostragem inicial dos SG-")
    p.add_argument("--sg-evals-per-gen", type=int, default=None, help="simulações reais por geração dos SG-")
    p.add_argument("--sg-retrain-every", type=int, default=2, help="retreina o substituto a cada N gerações")
    p.add_argument(
        "--sg-beta", "--saea-beta", dest="sg_beta", type=float, default=0.5,
        help="peso da incerteza na aquisição LCB/UCB dos SG-",
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[42], help="sementes dos algoritmos evolutivos")
    p.add_argument("--baseline-seeds", type=int, nargs="+", default=[4711], help="sementes da baseline no MATSim")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--pc", type=float, default=0.9)
    p.add_argument("--pm", type=float, default=0.2)
    p.add_argument("--iterations", type=int, default=None)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--xmx", default="8g")
    p.add_argument("--stm-info-dir", default=None)
    p.add_argument("--verbose", action="store_true")
    return p.parse_args(argv)


def build_evaluator(args):
    sc = Path(args.scenario)
    sched, veh = sc / "schedule.xml", sc / "vehicles.xml"
    net, plans, cfg_xml = sc / "network.xml.gz", sc / "plans.xml", sc / "config.xml"
    csv_path = sc / "link_lengths.csv"

    if not csv_path.exists():
        extract_link_lengths.main(str(net), str(sched), str(csv_path))

    base = Baseline(sched, veh)
    lengths = load_link_lengths(csv_path)

    if args.mock:
        runs_dir = Path(args.runs) / "mock_opt"
        cfg = EvalConfig(
            classpath="mock.jar",
            seed=args.baseline_seeds[0],
            baseline_seeds=(args.baseline_seeds[0],),
            metrics_source="events",
            config_beside_template=False,
            cleanup=False,
        )
        ev = Evaluator(base, lengths, cfg_xml, net, plans, runs_dir=runs_dir, cfg=cfg, runner=AnalyticalMockRunner())
        ev.n_agents = 500
        ev.calibrate()
        return ev, runs_dir

    if not args.classpath:
        sys.exit("Erro: informe --classpath para rodar com o MATSim real ou use --mock para teste sem Java.")

    extra = {"STM.stmInfoDir": str(Path(args.stm_info_dir).resolve())} if args.stm_info_dir else {}
    cfg = EvalConfig(
        classpath=args.classpath,
        jvm_args=(f"-Xmx{args.xmx}", "-Duser.language=en", "-Duser.country=US"),
        seed=args.baseline_seeds[0],
        baseline_seeds=tuple(args.baseline_seeds),
        last_iteration=args.iterations,
        threads=args.threads,
        extra_params=extra,
        metrics_source="events",
    )
    runs_dir = Path(args.runs)
    ev = Evaluator(base, lengths, cfg_xml, net, plans, runs_dir=runs_dir, cfg=cfg)
    ev.calibrate()
    return ev, runs_dir


def run_one(ev, algo, seed, args):
    """Executa um algoritmo/semente e devolve ``(OptimizationResult, métricas de validação do substituto | None)``."""
    if algo in SG_ALGOS:
        extra = {"n_neighbors": args.n_neighbors} if algo == "sg-moead" else {}
        opt, _, val_m = run_sg_algorithm(
            ev,
            algo,
            pop_size=args.pop_size,
            n_gen=args.n_gen,
            seed=seed,
            workers=args.workers,
            pc=args.pc,
            pm=args.pm,
            max_evals=args.sg_max_evals,
            init_evals=args.sg_init_evals,
            evals_per_gen=args.sg_evals_per_gen,
            retrain_every=args.sg_retrain_every,
            beta=args.sg_beta,
            return_diagnostics=True,
            **extra,
        )
        return opt, val_m
    opt = run_algorithm(
        ev,
        algo=algo,
        pop_size=args.pop_size,
        n_gen=args.n_gen,
        seed=seed,
        workers=args.workers,
        pc=args.pc,
        pm=args.pm,
        n_neighbors=args.n_neighbors,
        verbose=args.verbose,
    )
    return opt, None


def main(argv=None):
    args = parse(argv)
    ev, runs_dir = build_evaluator(args)
    algos = expand_algos(args.algo)

    outcomes = []
    for algo in algos:
        for seed in args.seeds:
            print(f"\n>>> Executando {algo_label(algo)} (seed={seed}, pop={args.pop_size}, gen={args.n_gen}) ...")
            opt, val_m = run_one(ev, algo, seed, args)
            if val_m is not None:
                print(
                    f"    Validação Substituto (5-fold CV): "
                    f"R2={val_m['mean_r2']:.3f} | MAE={val_m['mean_mae']:.4f} | "
                    f"Spearman={val_m['mean_spearman']:.3f}"
                )
            out_file = runs_dir / f"opt_{algo}_seed{seed}.json"
            opt.save_json(out_file)
            outcomes.append(opt)
            print(
                f"    Salvo em {out_file} | evals={len(opt.all_results)} | "
                f"fronteira={len(opt.front_f)} pontos | tempo={opt.runtime_s:.2f}s"
            )

    fronts = [o.front_f for o in outcomes if len(o.front_f)]
    if fronts:
        ref_f = reference_front(*fronts)
        ideal = ref_f.min(axis=0)
        nadir = ref_f.max(axis=0)
        ref_norm = (ref_f - ideal) / np.where((nadir - ideal) == 0, 1.0, (nadir - ideal))

        summary = []
        print("\n=== Comparação de Métricas de Pareto ===")
        for opt in outcomes:
            m = run_metrics(opt.all_results, ideal=ideal, nadir=nadir, ref_front=ref_norm)
            row = {"algorithm": opt.algorithm, "label": algo_label(opt.algorithm), "seed": opt.seed, **m}
            summary.append(row)
            print(
                f"{algo_label(opt.algorithm):10s} (seed={opt.seed}) | "
                f"Evals={m['n_total']:3d} | HV={m['hv']:.4f} | IGD={m['igd']:.4f} | "
                f"FeasRate={m['feasibility_rate']:.3f} | MeanCV={m['mean_cv']:.4f} | Front={m['n_front']}"
            )
        (runs_dir / "comparison_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
