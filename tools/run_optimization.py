"""Executa NSGA-II, MOEA/D, SG-NSGA-II e SG-MOEA/D sobre o cenário do bus_opt e compara as fronteiras.

NSGA-II e MOEA/D avaliam 100% das soluções no MATSim; SG-NSGA-II e SG-MOEA/D (prefixo SG-) usam o mesmo
modelo substituto neural e o mesmo orçamento reduzido de simulações reais.

PROTOCOLO DE COMPARAÇÃO (ver src/protocol.py)
  * orçamento = simulações reais DISTINTAS por execução (--budget; os SG- usam --sg-max-evals, por padrão
    a metade). Acertos de cache e fenótipos repetidos não gastam orçamento, e o cache compartilhado entre
    algoritmos e sementes deixa de influenciar contagem e custo;
  * a semente do MATSim varia com a semente evolutiva (igual para todos os algoritmos numa mesma semente);
  * HV e IGD usam uma referência FIXA (reference.json), criada uma vez a partir do cenário;
  * as sementes são o laço externo: se a campanha for interrompida, todos os algoritmos têm as mesmas.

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
from metrics import run_metrics  # noqa: E402
from optimizers import ALGO_GROUPS, ALGO_LABELS, SG_ALGOS, algo_label, expand_algos, run_algorithm  # noqa: E402
from protocol import load_or_create_reference, matsim_seed_for_run  # noqa: E402
from surrogate import run_sg_algorithm  # noqa: E402


class AnalyticalMockRunner:
    """Simulador leve sem Java para validar o fluxo completo em nível de rotas antes de rodar o MATSim."""

    def __init__(self, n_agents=500, base_routes=None, base_deps=None):
        self.n_agents = n_agents
        self.base_routes = base_routes
        self.base_deps = base_deps

    def __call__(self, config_path, run_dir):
        run_dir = Path(run_dir)
        root = etree.parse(str(run_dir / "transitSchedule.xml")).getroot()
        deps = len(root.findall(".//departure"))
        routes = len(root.findall(".//transitRoute"))
        out = run_dir / "output"
        out.mkdir(parents=True, exist_ok=True)

        ref_routes = max(self.base_routes or routes or 1, 1)
        ref_deps = max(self.base_deps or deps or 1, 1)
        route_ratio = min(1.0, routes / ref_routes)
        dep_ratio = deps / ref_deps

        avg_wait_min = 4.0 + 3.5 / max(dep_ratio, 0.05)
        wait_s = avg_wait_min * 60.0
        pt_users = max(1, int(round(self.n_agents * min(1.0, 0.72 + 0.28 * route_ratio))))
        score = -45.0 - 0.35 * avg_wait_min - 10.5 * max(0.0, 1.0 - route_ratio)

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
    p.add_argument(
        "--budget", type=int, default=None,
        help="orçamento de simulações reais DISTINTAS por execução de NSGA-II/MOEA/D (padrão: pop-size * n-gen); "
             "os SG- usam --sg-max-evals (padrão: metade deste orçamento)",
    )
    p.add_argument("--max-gen-factor", type=float, default=3.0,
                   help="teto de gerações de NSGA-II/MOEA/D = fator * orçamento / pop-size (evita laço sem fim com duplicatas)")
    p.add_argument("--patience", type=int, default=5,
                   help="NSGA-II/MOEA/D param após N gerações seguidas sem nenhuma simulação nova")
    p.add_argument("--n-neighbors", type=int, default=15, help="tamanho da vizinhança do MOEA/D e do SG-MOEA/D")
    p.add_argument(
        "--sg-max-evals", "--saea-max-evals", dest="sg_max_evals", type=int, default=None,
        help="orçamento de simulações reais DISTINTAS dos algoritmos SG- (padrão: metade do --budget)",
    )
    p.add_argument("--sg-init-evals", type=int, default=None, help="simulações reais da amostragem inicial dos SG-")
    p.add_argument("--sg-evals-per-gen", type=int, default=None, help="simulações reais por geração dos SG-")
    p.add_argument("--sg-retrain-every", type=int, default=2, help="retreina o substituto a cada N gerações")
    p.add_argument(
        "--sg-beta", "--saea-beta", dest="sg_beta", type=float, default=0.5,
        help="peso da incerteza na aquisição LCB/UCB dos SG-",
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[42],
                   help="sementes dos algoritmos evolutivos (use >= --min-seeds para ter inferência estatística)")
    p.add_argument("--min-seeds", type=int, default=20,
                   help="abaixo disto o script avisa que a comparação estatística não é confiável")
    p.add_argument("--baseline-seeds", type=int, nargs="+", default=[4711], help="sementes da baseline no MATSim")
    p.add_argument(
        "--matsim-seed-mode", choices=("run", "fixed"), default="run",
        help="run: a semente do MATSim deriva da semente evolutiva (padrão); fixed: a 1ª de --baseline-seeds para tudo (antigo)",
    )
    p.add_argument("--reference", default=None,
                   help="reference.json com a caixa de normalização FIXA (padrão: <runs>/reference.json, criado se não existir)")
    p.add_argument("--z1-bounds", type=float, nargs=2, metavar=("LO", "HI"), default=None,
                   help="limites de Z1 (min) da caixa de normalização ao criar o reference.json")
    p.add_argument("--ref-measure-z1", action="store_true",
                   help="ao criar o reference.json, mede o Z1 do serviço máximo (1 simulação) como limite inferior de Z1")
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

    base = Baseline(sched, veh)
    needed_links = {lk for r in base.routes for lk in r.links}
    if not csv_path.exists():
        extract_link_lengths.main(str(net), str(sched), str(csv_path))
    lengths = load_link_lengths(csv_path)
    if not needed_links.issubset(lengths):
        extract_link_lengths.main(str(net), str(sched), str(csv_path))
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
        runner = AnalyticalMockRunner(n_agents=500, base_routes=base.R, base_deps=int(base.c0.sum()))
        ev = Evaluator(base, lengths, cfg_xml, net, plans, runs_dir=runs_dir, cfg=cfg, runner=runner)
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


def run_one(ev, algo, seed, args, matsim_seed=None):
    """Executa um algoritmo/semente e devolve ``(OptimizationResult, métricas de validação do substituto | None)``."""
    budget = args.budget if args.budget is not None else args.pop_size * args.n_gen
    if algo in SG_ALGOS:
        extra = {"n_neighbors": args.n_neighbors} if algo == "sg-moead" else {}
        max_evals = args.sg_max_evals
        if max_evals is None and args.budget is not None:
            max_evals = max(args.pop_size + 4, args.budget // 2)
        opt, _, val_m = run_sg_algorithm(
            ev,
            algo,
            pop_size=args.pop_size,
            n_gen=args.n_gen,
            seed=seed,
            workers=args.workers,
            pc=args.pc,
            pm=args.pm,
            max_evals=max_evals,
            init_evals=args.sg_init_evals,
            evals_per_gen=args.sg_evals_per_gen,
            retrain_every=args.sg_retrain_every,
            beta=args.sg_beta,
            return_diagnostics=True,
            matsim_seed=matsim_seed,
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
        budget=budget,
        matsim_seed=matsim_seed,
        max_gen_factor=args.max_gen_factor,
        patience=args.patience,
    )
    return opt, None


def _fmt(v, nd=4):
    return "  n/d " if v is None else f"{v:.{nd}f}"


def summarize_runs(outcomes, ref):
    """Métricas de cada execução com a referência FIXA ``ref``, sobre o prefixo que cabe no orçamento."""
    ref_norm = ref.normalize(ref.ref_front) if ref.ref_front else None
    rows = []
    for opt in outcomes:
        res = opt.results_at_budget()
        m = run_metrics(res, ideal=ref.ideal, nadir=ref.nadir, ref_front=ref_norm, hv_ref=ref.hv_ref)
        d = opt.to_dict()
        rows.append({
            "algorithm": opt.algorithm, "label": algo_label(opt.algorithm), "seed": opt.seed, **m,
            "matsim_seed": opt.matsim_seed, "budget": opt.budget, "n_sim": opt.n_sim,
            "n_sim_at_budget": d["n_sim_at_budget"], "sim_cost_s": d["sim_cost_s"], "wall_time_s": d["runtime_s"],
            "stop_reason": opt.stop_reason, "status_rates": d["status"]["rates"],
            "feasible_given_simulated": d["status"]["feasible_given_simulated"],
        })
    return rows


def main(argv=None):
    args = parse(argv)
    ev, runs_dir = build_evaluator(args)
    algos = expand_algos(args.algo)
    ref_path = Path(args.reference) if args.reference else runs_dir / "reference.json"
    ref = load_or_create_reference(ev, ref_path, z1_bounds=args.z1_bounds, measure_z1_ideal=args.ref_measure_z1)
    print(f"Referência fixa ({ref.source}) em {ref_path}: ideal={tuple(round(v, 4) for v in ref.ideal)} "
          f"nadir={tuple(round(v, 4) for v in ref.nadir)} hv_ref={ref.hv_ref}")
    if len(args.seeds) < args.min_seeds:
        print(f"AVISO: {len(args.seeds)} semente(s) < {args.min_seeds}. Os testes estatísticos de plot_results.py "
              f"não terão poder para distinguir algoritmos (veja stats.min_p_exact).")

    outcomes = []
    for seed in args.seeds:
        msim = matsim_seed_for_run(seed, args.matsim_seed_mode, fixed=args.baseline_seeds[0], avoid=args.baseline_seeds)
        for algo in algos:
            print(f"\n>>> Executando {algo_label(algo)} (seed={seed}, matsim_seed={msim}, pop={args.pop_size}, gen={args.n_gen}) ...")
            opt, val_m = run_one(ev, algo, seed, args, matsim_seed=msim)
            if val_m is not None:
                print(
                    f"    Validação Substituto (5-fold CV): "
                    f"R2={val_m['mean_r2']:.3f} | MAE={val_m['mean_mae']:.4f} | "
                    f"Spearman={val_m['mean_spearman']:.3f}"
                )
            out_file = runs_dir / f"opt_{algo}_seed{seed}.json"
            opt.save_json(out_file)
            outcomes.append(opt)
            d = opt.to_dict()
            extra_sims = opt.n_sim - d["n_sim_at_budget"]
            print(
                f"    Salvo em {out_file} | sims reais={d['n_sim_at_budget']}/{opt.budget} "
                f"(parou por {opt.stop_reason}" + (f"; {extra_sims} além do orçamento descartadas" if extra_sims > 0 else "")
                + f") | requisições={d['n_requests_total']} | fronteira={len(opt.front_f)} pontos | "
                f"custo simulado={opt.sim_cost_s:.1f}s | tempo={opt.runtime_s:.2f}s"
            )

    if any(len(o.front_f) for o in outcomes):
        summary = summarize_runs(outcomes, ref)
        print("\n=== Comparação de Métricas de Pareto (referência fixa, no orçamento) ===")
        for row in summary:
            r = row["status_rates"]
            print(
                f"{row['label']:10s} (seed={row['seed']}) | "
                f"Sims={row['n_sim_at_budget']:4d} | HV={row['hv']:.4f} | IGD={_fmt(row['igd'])} | "
                f"Viável/simulado={row['feasible_given_simulated']:.3f} | "
                f"Falhas={r['failed']:.3f} | InvEstático={r['static_infeasible']:.3f} | Front={row['n_front']}"
            )
        (runs_dir / "comparison_summary.json").write_text(json.dumps(summary, indent=2))
        if not ref.ref_front:
            print("\nIGD indisponível: a fronteira de referência ainda não foi congelada. "
                  "Ela é criada por tools/plot_results.py (--freeze-ref-front) com TODAS as execuções da campanha.")
        print("Testes estatísticos, curvas de HV x simulações e figuras: "
              f"python tools/plot_results.py --runs {runs_dir} --scenario {args.scenario}")


if __name__ == "__main__":
    main()
