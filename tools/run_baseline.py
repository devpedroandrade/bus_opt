"""Primeira rodada REAL do avaliador: calibra a baseline no MATSim e (opcional) avalia 2 vizinhos.

Uso, a partir da raiz do projeto (o separador do classpath é ; no Windows e : no Linux):

    python tools/run_baseline.py --classpath "matsim-project.jar;libs/*" --seeds 1 2 3
    python tools/run_baseline.py --classpath ... --demo          # + linha mais fraca desligada, + n enxuto

Arquivos esperados em --scenario (troque os nomes com --schedule/--vehicles/--config/--network/--plans):
    schedule.xml  vehicles.xml  config.xml (o template)  network.xml.gz  plans.xml
O CSV de comprimentos de link é gerado na 1ª vez (tools/extract_link_lengths.py).

O que sai: runs/<chave>/ (config, schedule decodificado, fitness.json, scorestats.csv, matsim.log),
runs/dataset.jsonl (treino do substituto neural) e o resumo abaixo no terminal.
NÃO precisa do Java novo: por padrão (--metrics-source events) a espera e a cobertura saem dos EVENTOS
do MATSim, lidos pelo Python; o fitness.json antigo, se existir, só serve para conferir o Z2.
Com --metrics-source fitness_json o avaliador exige o fitness.json schema 2 (Java corrigido);
--allow-legacy aceita o schema 1 (Z1 e cobertura viram proxies) só para testar o encanamento.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
import extract_link_lengths                                    # noqa: E402
from decoder import Baseline                                   # noqa: E402
from evaluator import EvalConfig, Evaluator, load_link_lengths  # noqa: E402


def parse(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--scenario", default="scenario")
    for k, v in dict(schedule="schedule.xml", vehicles="vehicles.xml", config="config.xml",
                     network="network.xml.gz", plans="plans.xml").items():
        a.add_argument(f"--{k}", default=None, help=f"padrão: <scenario>/{v}")
    a.add_argument("--lengths", default=None, help="padrão: <scenario>/link_lengths.csv")
    a.add_argument("--runs", default="runs")
    a.add_argument("--classpath", required=True)
    a.add_argument("--java", default="java")
    a.add_argument("--xmx", default="8g")
    a.add_argument("--seeds", type=int, nargs="+", default=[4711], help="sementes da baseline (use 3-5)")
    a.add_argument("--iterations", type=int, default=None, help="controller.lastIteration (padrão: o do template)")
    a.add_argument("--threads", type=int, default=None, help="global.numberOfThreads")
    a.add_argument("--timeout-h", type=float, default=3.0)
    a.add_argument("--stm-info-dir", default=None, help="pasta com stm_stop_routes.csv e stm_stop_loading.csv")
    a.add_argument("--stm-info-param", default="stmInfoDir", help="nome do parâmetro no módulo STM (confira o STMConfigGroup)")
    a.add_argument("--metrics-source", choices=("events", "fitness_json"), default="events")
    a.add_argument("--allow-legacy", action="store_true")
    a.add_argument("--demo", action="store_true")
    return a.parse_args(argv)


def build_evaluator(args, runner=None):
    sc = Path(args.scenario)
    pick = lambda v, d: Path(v) if v else sc / d                         # noqa: E731
    sched, veh = pick(args.schedule, "schedule.xml"), pick(args.vehicles, "vehicles.xml")
    net, plans = pick(args.network, "network.xml.gz"), pick(args.plans, "plans.xml")
    cfg_xml, csv = pick(args.config, "config.xml"), pick(args.lengths, "link_lengths.csv")
    if not csv.exists():
        extract_link_lengths.main(str(net), str(sched), str(csv))
    extra = {f"STM.{args.stm_info_param}": str(Path(args.stm_info_dir).resolve())} if args.stm_info_dir else {}
    cfg = EvalConfig(classpath=args.classpath, java=args.java,
                 jvm_args=(f"-Xmx{args.xmx}", "-Duser.language=en", "-Duser.country=US"),
                 seed=args.seeds[0], baseline_seeds=tuple(args.seeds), last_iteration=args.iterations, threads=args.threads,
                 timeout_s=args.timeout_h * 3600, extra_params=extra, allow_legacy=args.allow_legacy,
                 metrics_source=args.metrics_source)
    base = Baseline(sched, veh)
    return Evaluator(base, load_link_lengths(csv), cfg_xml, net, plans, runs_dir=args.runs, cfg=cfg, runner=runner)


def summarize(r):
    m = r.metrics
    return (f"{r.status:17s} F=(Z1 {r.f[0]:7.3f} min, Z2 {r.f[1]:9.1f} km)  CV={r.cv:.4f}  viável={r.feasible}  "
            f"R={m['r_active']}  hw_max={m['headway_max_s'] / 60:.1f} min"
            + (f"  score={m['avg_score']:.2f}  cobertura={m['coverage']:.3f}" if "avg_score" in m else "")
            + (f"  [{r.error}]" if r.error else ""))


def run(args, runner=None):
    ev = build_evaluator(args, runner)
    b = ev.base
    preview_r = min(b.R, 10)
    nmin_str = "; ".join(f"{b.routes[r].route_id}={ev.n_min[r].tolist()}" for r in range(preview_r))
    if b.R > preview_r:
        nmin_str += f"; ... (+{b.R - preview_r} rotas)"
    print(f"cenário: R={b.R} rotas ({len(b.lines)} linhas), H={b.H} faixas | R_min={ev.r_min} R_max={ev.r_max} | "
          f"tag={ev.tag}\nn_min por rota (faixas): {nmin_str}")
    print(f"calibrando a baseline (sementes {list(args.seeds)}) ...")
    ref = ev.calibrate()
    print("referência:", json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in ref.items()}))
    out = {"ref": ref, "baseline": ev.evaluate(ev.y0, ev.n0)}
    print("baseline  ", summarize(out["baseline"]))
    gap = out["baseline"].metrics.get("z2_gap_km")
    if gap is not None:
        print(f"conferência Z2: Python - Java = {gap:.1f} km ({100 * gap / out['baseline'].f[1]:.1f}%): "
              "esperado ~ soma do 1º link de cada partida; fora disso, investigue decoder ou rede")
    if args.demo:
        y, n = ev.y0.copy(), ev.n0.copy()
        weak = int(np.argmin(b.c0.sum(axis=1)))
        y_off = y.copy()
        y_off[weak] = 0
        n_lo = np.where(
            b.mask,
            np.minimum(np.maximum(np.ceil(0.75 * b.n_base).astype(int), np.maximum(ev.n_min, 1)), b.n_max[:, None]),
            0,
        )
        for nome, (yy, nn) in {f"sem {b.routes[weak].route_id}": (y_off, n), "n x0,75": (y, n_lo)}.items():
            out[nome] = ev.evaluate(yy, nn)
            print(f"{nome:10s}", summarize(out[nome]))
    return out


if __name__ == "__main__":
    run(parse())
