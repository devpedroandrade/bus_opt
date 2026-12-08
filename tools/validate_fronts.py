"""Reavalia as fronteiras finais com sementes do MATSim INDEPENDENTES das da busca (auditoria, 5.3 e 10.2).

Por que: a busca escolhe indivíduos com UMA semente do MATSim por execução. A fronteira final foi
selecionada sobre o ruído dessa semente e é otimista. Aqui cada ponto da fronteira é reavaliado em
``--n-seeds`` sementes novas (as mesmas para todos os algoritmos e execuções) e a BASELINE é medida
nessas mesmas sementes e na mesma quantidade, de modo que candidato e baseline são comparados em
igualdade (média de R sementes contra média de R sementes). Z2 e as restrições estáticas são exatos.

Para cada ``opt_<algo>_seed<s>.json`` grava ``val_<algo>_seed<s>.json`` com os pontos reavaliados, a
fronteira revalidada (não-dominados dos que continuam viáveis), o viés otimista (Z1 revalidado menos
Z1 da busca) e, havendo ``reference.json``, o HV antes e depois. ``plot_results.py --validated``
usa esses arquivos nas tabelas e testes.

Custo: (pontos de cada fronteira) x ``--n-seeds`` simulações por execução. ``--max-points`` reduz o custo
para uma checagem rápida, mas a fronteira revalidada passa a ser um SUBCONJUNTO: não a use nas tabelas
e testes (``plot_results.py --validated``) sem reavaliar a fronteira inteira. Exemplos:
  python tools/validate_fronts.py --mock --runs runs --n-seeds 3
  python tools/validate_fronts.py --classpath "projeto.jar:libs/*" --runs runs --n-seeds 5 --workers 2
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]

import run_optimization as RO  # noqa: E402
from individual import Individual  # noqa: E402
from metrics import pareto_front  # noqa: E402
from protocol import ReferenceSpec, revalidate, validation_seeds  # noqa: E402


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenario", default="scenario")
    p.add_argument("--runs", default="runs")
    p.add_argument("--classpath", default="", help="obrigatório sem --mock")
    p.add_argument("--mock", action="store_true", help="simulador analítico leve sem Java/MATSim")
    p.add_argument("--baseline-seeds", type=int, nargs="+", default=[4711], help="sementes da baseline usadas na busca")
    p.add_argument("--n-seeds", type=int, default=None,
                   help="nº de sementes de validação (padrão: a quantidade de --baseline-seeds, mínimo 3)")
    p.add_argument("--algos", nargs="+", default=None, help="filtra algoritmos (ids: nsga2 moead sg-nsga2 sg-moead)")
    p.add_argument("--max-points", type=int, default=None,
                   help="reavalia no máximo N pontos por fronteira (espaçados ao longo de Z1)")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--iterations", type=int, default=None)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--xmx", default="8g")
    p.add_argument("--stm-info-dir", default=None)
    p.add_argument("--reference", default=None, help="reference.json (padrão: <runs>/reference.json, se existir)")
    return p.parse_args(argv)


def _spread(n, k):
    """``k`` índices espaçados de 0 a n-1 (inclui as pontas)."""
    return list(range(n)) if k is None or k >= n else sorted({int(round(i)) for i in np.linspace(0, n - 1, k)})


def validate_record(ev, rec, vseeds, val_ref, spec=None, max_points=None, workers=1):
    """Reavalia a fronteira de UMA execução e devolve o dict que vai para ``val_*.json``."""
    genos = rec.get("front_genotypes", [])
    f_search = np.asarray(rec.get("front_f", []), dtype=float).reshape(-1, 2)
    keep = _spread(len(genos), max_points)
    inds = [
        Individual(np.array(genos[i]["M"])) if "M" in genos[i]
        else Individual(np.array(genos[i]["y"]), np.array(genos[i]["n"]))
        for i in keep
    ]
    out = revalidate(ev, inds, vseeds, val_ref, workers=workers)

    points = []
    for i, o in zip(keep, out):
        points.append(dict(f_search=f_search[i].tolist(), f_val=o["f"], z1_per_seed=o["z1_per_seed"], g=o["g"],
                           cv=o["cv"], feasible=o["feasible"], measured=o["measured"],
                           genotype=genos[i], **({"error": o["error"]} if "error" in o else {})))
    good = [pt for pt in points if pt["feasible"] and pt["measured"]]
    if good:
        F = np.asarray([pt["f_val"] for pt in good], dtype=float)
        nd = pareto_front(F)
        order = np.argsort(nd[:, 0])
        nd = nd[order]
        geno_nd = []
        for row in nd:                       # associa cada ponto não-dominado ao seu genótipo
            j = int(np.flatnonzero(np.all(np.isclose(F, row), axis=1))[0])
            geno_nd.append(good[j]["genotype"])
    else:
        nd, geno_nd = np.zeros((0, 2)), []

    bias = [pt["f_val"][0] - pt["f_search"][0] for pt in points if np.isfinite(pt["f_val"][0])]
    res = dict(
        algorithm=rec["algorithm"], seed=rec["seed"], validation_seeds=list(vseeds),
        reference={k: val_ref[k] for k in ("z1", "score", "pt_users", "seeds")},
        n_front_in=len(genos), n_revalidated=len(points), n_still_feasible=len(good),
        z1_optimism_mean=float(np.mean(bias)) if bias else None,
        points=points, front_f_validated=nd.tolist(), front_genotypes_validated=geno_nd,
    )
    if spec is not None:
        res["hv_search"] = spec.hv(f_search[keep]) if len(keep) else 0.0
        res["hv_validated"] = spec.hv(nd)
    return res


def main(argv=None):
    args = parse(argv)
    ev, runs_dir = RO.build_evaluator(SimpleNamespace(
        scenario=args.scenario, runs=args.runs, classpath=args.classpath, mock=args.mock,
        baseline_seeds=args.baseline_seeds, iterations=args.iterations, threads=args.threads,
        xmx=args.xmx, stm_info_dir=args.stm_info_dir))
    wanted = {a.lower() for a in args.algos} if args.algos else None
    recs = []
    for f in sorted(Path(runs_dir).glob("opt_*_seed*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if wanted is None or str(d.get("algorithm", "")).lower() in wanted:
            recs.append(d)
    if not recs:
        sys.exit(f"Nenhum opt_*_seed*.json em {runs_dir}")

    n_seeds = args.n_seeds if args.n_seeds else max(3, len(args.baseline_seeds))
    used = set(args.baseline_seeds) | {int(r["matsim_seed"]) for r in recs if r.get("matsim_seed") is not None}
    vseeds = validation_seeds(n_seeds, avoid=used)
    val_ref = ev.measure_reference(vseeds, workers=args.workers)          # baseline nas MESMAS sementes e na mesma quantidade
    ref_path = Path(args.reference) if args.reference else Path(runs_dir) / "reference.json"
    spec = ReferenceSpec.load(ref_path) if ref_path.exists() else None
    print(f"Sementes de validação: {vseeds} | baseline: Z1={val_ref['z1']:.4f} min, score={val_ref['score']:.3f}, "
          f"usuários de PT={val_ref['pt_users']:.1f}")

    for rec in recs:
        res = validate_record(ev, rec, vseeds, val_ref, spec=spec, max_points=args.max_points, workers=args.workers)
        out = Path(runs_dir) / f"val_{rec['algorithm']}_seed{rec['seed']}.json"
        out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        bias = res["z1_optimism_mean"]
        extra = f" | HV busca={res['hv_search']:.4f} -> validado={res['hv_validated']:.4f}" if spec is not None else ""
        print(f"{rec['algorithm']:9s} seed={rec['seed']}: {res['n_still_feasible']}/{res['n_revalidated']} continuam viáveis | "
              f"viés de Z1 = {'n/d' if bias is None else f'{bias:+.4f} min'}{extra} -> {out.name}")


if __name__ == "__main__":
    main()
