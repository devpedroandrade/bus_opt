"""Análise estatística e geração de figuras (PDF + PNG 300 DPI) para o bus_opt.

Protocolo de comparação (ver src/protocol.py e src/stats.py):
  * HV e IGD usam a referência FIXA de ``<runs>/reference.json`` (caixa de normalização analítica e
    fronteira de referência congelada), nunca a união de quem está sendo comparado;
  * as execuções são recortadas por orçamento de SIMULAÇÕES REAIS (``--budgets``): ``own`` (cada uma no
    seu orçamento), ``common`` (todas no menor orçamento: mesmas simulações para todos) ou um número;
  * testes de Mann–Whitney (ou Wilcoxon pareado, ``--paired``), A12 e correção de Holm por métrica;
  * Figura 2: HV x simulações reais (mediana e IQR entre sementes) e viabilidade entre as simuladas.
"""
import argparse
import csv
import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import GroupKFold, KFold

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]

from decoder import Baseline  # noqa: E402
from metrics import hypervolume_2d, igd, nondominated, normalize, pareto_front, reference_front  # noqa: E402
from optimizers import ALGO_LABELS, algo_label  # noqa: E402
from protocol import ReferenceSpec, freeze_reference_front, front_at_budget, hv_curve  # noqa: E402
from stats import a12_label, compare_algorithms, summarize  # noqa: E402
from surrogate import TARGET_NAMES, SurrogateEnsemble, evaluate_regression, load_dataset_jsonl  # noqa: E402

LEGACY_ALGO_IDS = {"saea": "sg-nsga2"}
ALGO_ORDER = tuple(ALGO_LABELS)

LINE_WIDTH = 1.4
MARKER_SIZE = 5.5
MARKER_EDGE = 0.6
GRID_STYLE = {"linestyle": "--", "linewidth": 0.5, "alpha": 0.25}

_STYLE_BASE = {
    "nsga2": ("#1F4E79", "o", "-"),
    "moead": ("#B4531D", "s", "-"),
    "sg-nsga2": ("#5E9BD0", "^", "--"),
    "sg-moead": ("#E3A15C", "D", "--"),
}
ALGO_STYLE = {
    algo: {"label": ALGO_LABELS[algo], "color": color, "marker": marker, "ls": ls}
    for algo, (color, marker, ls) in _STYLE_BASE.items()
}
FALLBACK_STYLE = {"color": "#4D4D4D", "marker": "o", "ls": "-"}
BAR_COLORS = ("#B0B0B0", "#4D8F8B", "#8C6E9E", "#C2A25A")
ANCHOR_MARKERS = {"Min Z1": "<", "Compromisso": "o", "Min Z2": ">"}


def canonical_algo(name):
    """Id canônico do algoritmo; mapeia o antigo ``saea`` para ``sg-nsga2``."""
    key = str(name).lower().strip()
    return LEGACY_ALGO_IDS.get(key, key)


def algo_style(algo):
    return ALGO_STYLE.get(algo, {"label": algo_label(algo), **FALLBACK_STYLE})


def anchor_short_name(name):
    """``Min Z1 (Menor Espera)`` -> ``Min $Z_1$`` (nome curto com subscrito)."""
    return name.split(" (")[0].replace("Z1", "$Z_1$").replace("Z2", "$Z_2$")


def _algo_rank(algo):
    return ALGO_ORDER.index(algo) if algo in ALGO_ORDER else len(ALGO_ORDER)


def _ordered(by_algo):
    return sorted(by_algo.items(), key=lambda kv: (_algo_rank(kv[0]), kv[0]))


def configure_matplotlib():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 10,
            "mathtext.default": "regular",
            "axes.titlesize": 10,
            "axes.titleweight": "normal",
            "axes.titlelocation": "left",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.linestyle": GRID_STYLE["linestyle"],
            "grid.linewidth": GRID_STYLE["linewidth"],
            "grid.alpha": GRID_STYLE["alpha"],
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "lines.linewidth": LINE_WIDTH,
            "lines.markersize": MARKER_SIZE,
            "lines.markeredgewidth": MARKER_EDGE,
            "legend.frameon": False,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def style_axes(ax, grid_axis="both"):
    """Eixos sóbrios: sem bordas superior/direita, traço fino e grade sutil atrás dos dados."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.8)
    ax.set_axisbelow(True)
    ax.grid(True, axis=grid_axis, **GRID_STYLE)
    ax.tick_params(width=0.8, length=3.0)


def _markevery(n_points, target=8):
    """Passo de marcadores para manter cerca de ``target`` símbolos por curva."""
    return max(1, int(np.ceil(n_points / target)))


def plot_series(ax, x, y, st, label=None, n_markers=8):
    """Curva fina com marcadores geométricos discretos (preenchidos, borda branca fina)."""
    ax.plot(
        x,
        y,
        color=st["color"],
        linestyle=st["ls"],
        linewidth=LINE_WIDTH,
        marker=st["marker"],
        markersize=MARKER_SIZE,
        markeredgewidth=MARKER_EDGE,
        markeredgecolor="white",
        markevery=_markevery(len(x), n_markers),
        label=label if label is not None else st["label"],
    )


def shared_legend(fig, ax):
    """Legenda única abaixo da figura, sem caixa, a partir dos rótulos de ``ax``."""
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.0),
            ncol=len(labels),
            frameon=False,
            columnspacing=1.6,
            handlelength=2.2,
        )


def save_figure(fig, out_dir, stem):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    pdf_file = out_path / f"{stem}.pdf"
    png_file = out_path / f"{stem}.png"
    fig.savefig(pdf_file, bbox_inches="tight")
    fig.savefig(png_file, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return pdf_file, png_file


def load_opt_results(runs_dir, algos=None):
    runs_path = Path(runs_dir)
    wanted = {canonical_algo(a) for a in algos} if algos else None
    records = []
    for path in sorted(runs_path.glob("opt_*_seed*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        algo = canonical_algo(data.get("algorithm", ""))
        if wanted and algo not in wanted:
            continue
        data["algorithm"] = algo
        records.append(data)
    records.sort(key=lambda r: (_algo_rank(r["algorithm"]), str(r["algorithm"]), int(r.get("seed", 0))))
    return records


def load_reference(runs_dir, path=None):
    """``ReferenceSpec`` de ``path`` (padrão ``<runs>/reference.json``) ou None se não existir."""
    p = Path(path) if path else Path(runs_dir) / "reference.json"
    return ReferenceSpec.load(p) if p.exists() else None


def _own_budget(rec):
    """Orçamento de simulações reais da execução (campo ``budget``; sem ele, o último ``n_sim`` do log)."""
    if rec.get("budget"):
        return int(rec["budget"])
    log = rec.get("eval_log") or []
    return int(log[-1]["n_sim"]) if log else int(rec.get("n_evaluations", 0))


def _budget_for(rec, budget):
    """Orçamento efetivo: ``budget`` explícito ou, se None, o da própria execução (None sem log: tudo)."""
    if budget is not None:
        return int(budget)
    return _own_budget(rec) if rec.get("eval_log") else None


def run_front(rec, budget=None, validated=False):
    """Fronteira (n, 2) da execução no orçamento de simulações reais.

    Com ``eval_log`` recorta o histórico no orçamento (``budget=None``: o da própria execução). Sem log
    (arquivos antigos) devolve a ``front_f`` salva, que não pode ser recortada. ``validated=True`` usa a
    fronteira reavaliada com sementes independentes (``tools/validate_fronts.py``), se houver.
    """
    if validated:
        arr = rec.get("validated_front_f")
        return np.asarray(arr if arr is not None else [], dtype=float).reshape(-1, 2)
    if rec.get("eval_log"):
        return front_at_budget(rec["eval_log"], _budget_for(rec, budget))
    return np.asarray(rec.get("front_f", []), dtype=float).reshape(-1, 2)


def _log_rates(rec, budget):
    """(n_sim no orçamento, nº de requisições, viável/simulado, CV médio) a partir do log; None sem log."""
    log = rec.get("eval_log")
    if not log:
        return None
    b = _budget_for(rec, budget)
    part = [r for r in log if b is None or r["n_sim"] <= b]
    n_sim = max((r["n_sim"] for r in part), default=0)
    # uma requisição repetida (mesma chave) não é uma simulação nova: conta só quando n_sim aumenta
    new, prev = [], 0
    for r in part:
        if r["n_sim"] > prev:
            new.append(r)
            prev = r["n_sim"]
    feas = sum(r["cls"] == "feasible" for r in new)
    return dict(n_sim=n_sim, n_requests=len(part), n_feasible=sum(r["feasible"] for r in part),
                feasible_given_simulated=(feas / len(new)) if new else 0.0,
                mean_cv=float(np.mean([r["cv"] for r in part])) if part else 0.0,
                feasibility_rate=float(np.mean([r["feasible"] for r in part])) if part else 0.0)


def compute_summary(records, hv_ref=(1.1, 1.1), ref=None, budget=None, validated=False):
    """Métricas por execução e agregadas por algoritmo.

    ``ref`` (``ReferenceSpec``): referência FIXA para HV (caixa analítica e ``hv_ref``) e IGD (fronteira
    congelada, ``igd`` = NaN se ainda não existir). Sem ``ref`` volta ao comportamento antigo, com ideal,
    nadir e fronteira de referência tirados da união das fronteiras recebidas: os números então
    dependem de QUEM está no conjunto e não são comparáveis entre análises diferentes.
    ``budget``: simulações reais a considerar em cada execução (None: o orçamento próprio de cada uma).
    Devolve ``(per_run, grouped, ref_f, ideal, nadir)``.
    """
    fronts = [run_front(rec, budget, validated) for rec in records]
    if ref is not None:
        ideal, nadir, hv_ref = np.asarray(ref.ideal, float), np.asarray(ref.nadir, float), ref.hv_ref
        ref_f = np.asarray(ref.ref_front, dtype=float).reshape(-1, 2) if ref.ref_front else None
    else:
        nonempty = [F for F in fronts if len(F)]
        if not nonempty:
            return [], {}, None, None, None
        ref_f = reference_front(*nonempty)
        ideal, nadir = ref_f.min(axis=0), ref_f.max(axis=0)
    ref_norm = normalize(ref_f, ideal, nadir) if ref_f is not None else None

    per_run = []
    for rec, F in zip(records, fronts):
        if len(F):
            Fn = pareto_front(normalize(F, ideal, nadir))
            hv_val = hypervolume_2d(Fn, hv_ref)
            igd_val = igd(Fn, ref_norm) if ref_norm is not None else float("nan")
        else:
            hv_val = 0.0
            igd_val = float("inf") if ref_norm is not None else float("nan")

        lg = None if validated else _log_rates(rec, budget)
        row = {
            "algorithm": str(rec["algorithm"]).lower(),
            "label": algo_label(rec["algorithm"]),
            "seed": int(rec["seed"]),
            "n_evaluations": int(lg["n_requests"]) if lg else int(rec["n_evaluations"]),
            "n_sim": int(lg["n_sim"]) if lg else int(rec.get("n_sim", rec["n_evaluations"])),
            "n_feasible": int(lg["n_feasible"]) if lg else int(rec["n_feasible"]),
            "feasibility_rate": float(lg["feasibility_rate"]) if lg else float(rec["feasibility_rate"]),
            "feasible_given_simulated": float(lg["feasible_given_simulated"]) if lg else float(
                (rec.get("status") or {}).get("feasible_given_simulated", float("nan"))),
            "mean_cv": float(lg["mean_cv"]) if lg else float(rec["mean_cv"]),
            "n_front": int(len(F)),
            "sim_cost_s": float(rec.get("sim_cost_s", float("nan"))),
            "runtime_s": float(rec.get("runtime_s", 0.0)),
            "hv": float(hv_val),
            "igd": float(igd_val),
        }
        per_run.append(row)

    grouped = {}
    metric_keys = ("n_evaluations", "n_sim", "hv", "igd", "feasibility_rate", "feasible_given_simulated", "mean_cv",
                   "n_front", "sim_cost_s", "runtime_s")
    for algo in sorted({r["algorithm"] for r in per_run}, key=lambda a: (_algo_rank(a), a)):
        rows = [r for r in per_run if r["algorithm"] == algo]
        agg = {"algorithm": algo, "label": algo_label(algo), "n_seeds": len(rows)}
        for k in metric_keys:
            vals = np.asarray([r[k] for r in rows], dtype=float)
            finite = vals[np.isfinite(vals)]
            if len(finite):
                sm = summarize(finite)
                agg[f"{k}_mean"], agg[f"{k}_std"], agg[f"{k}_median"] = sm["mean"], sm["std"], sm["median"]
                if k in ("hv", "igd"):
                    agg[f"{k}_q1"], agg[f"{k}_q3"] = sm["q1"], sm["q3"]
                    agg[f"{k}_ci_lo"], agg[f"{k}_ci_hi"] = sm["ci_lo"], sm["ci_hi"]
            else:
                fill = float("nan") if np.all(np.isnan(vals)) else float("inf")
                agg[f"{k}_mean"], agg[f"{k}_std"], agg[f"{k}_median"] = fill, 0.0, fill
        grouped[algo] = agg

    return per_run, grouped, ref_f, ideal, nadir


def common_budget(records):
    """Menor orçamento próprio entre as execuções: todas comparadas com o MESMO nº de simulações reais."""
    budgets = [_own_budget(rec) for rec in records if rec.get("eval_log")]
    return min(budgets) if budgets else None


def resolve_budgets(spec, records):
    """``['own', 'common', '150']`` -> ``[('own', None), ('common', B), ('150', 150)]`` (omite o que não se aplica)."""
    out = []
    for item in spec:
        key = str(item).lower()
        if key == "own":
            out.append(("own", None))
        elif key == "common":
            b = common_budget(records)
            if b is not None:
                out.append((f"common({b})", b))
        else:
            out.append((str(int(float(key))), int(float(key))))
    return out


def statistical_tests(per_run, metrics=(("hv", True), ("igd", False)), paired=False, alpha=0.05):
    """Mann–Whitney (ou Wilcoxon pareado), A12 e Holm entre todos os pares de algoritmos, por métrica."""
    algos = sorted({r["algorithm"] for r in per_run}, key=lambda a: (_algo_rank(a), a))
    rows = []
    for metric, higher in metrics:
        samples = {a: {r["seed"]: r[metric] for r in per_run if r["algorithm"] == a and np.isfinite(r[metric])}
                   for a in algos}
        if sum(len(v) > 0 for v in samples.values()) < 2:
            continue
        for row in compare_algorithms(samples, higher_is_better=higher, paired=paired, alpha=alpha, order=algos):
            rows.append({"metric": metric, **row, "a_label": algo_label(row["a"]), "b_label": algo_label(row["b"])})
    return rows


def export_statistical_tests(views, out_dir):
    """Grava ``statistical_tests.json/.csv``; ``views`` = ``{rótulo do orçamento: linhas de statistical_tests}``."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    flat = [{"budget": label, **row} for label, rows in views.items() for row in rows]
    (out_path / "statistical_tests.json").write_text(json.dumps(flat, indent=2), encoding="utf-8")
    if flat:
        with open(out_path / "statistical_tests.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(flat[0].keys()))
            writer.writeheader()
            writer.writerows(flat)
    return flat


def attach_validation(records, runs_dir):
    """Anexa ``validated_front_f`` (de ``val_<algo>_seed<seed>.json``) às execuções que têm validação."""
    n = 0
    for rec in records:
        f = Path(runs_dir) / f"val_{rec['algorithm']}_seed{rec['seed']}.json"
        if f.exists():
            data = json.loads(f.read_text(encoding="utf-8"))
            rec["validated_front_f"] = data.get("front_f_validated", [])
            n += 1
    return n


def export_summary_tables(per_run, grouped, out_dir):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    payload = {"per_run": per_run, "aggregated": list(grouped.values())}
    (out_path / "aggregated_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if grouped:
        rows = list(grouped.values())
        with open(out_path / "aggregated_metrics.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


def select_anchor_solutions(records, ideal, nadir):
    pool = []
    for rec in records:
        F = np.asarray(rec.get("front_f", []), dtype=float).reshape(-1, 2)
        genos = rec.get("front_genotypes", [])
        for f_vec, g in zip(F, genos):
            pool.append((f_vec, g, str(rec["algorithm"]).lower(), int(rec["seed"])))

    if not pool:
        return {}

    F_all = np.asarray([p[0] for p in pool], dtype=float)
    keep = nondominated(F_all)
    nd_pool = [p for p, k in zip(pool, keep) if k]
    nd_pool.sort(key=lambda p: (p[0][0], p[0][1]))

    F_nd = np.asarray([p[0] for p in nd_pool], dtype=float)
    Fn = normalize(F_nd, ideal, nadir)
    knee_idx = int(np.argmin(np.linalg.norm(Fn, axis=1)))

    anchors = {
        "Min Z1 (Menor Espera)": nd_pool[0],
        "Compromisso (Knee)": nd_pool[knee_idx],
        "Min Z2 (Menor Frota)": nd_pool[-1],
    }
    return anchors


def plot_pareto_fronts(records, ref_f, anchors, out_dir):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    by_algo = {}
    for rec in records:
        algo = canonical_algo(rec["algorithm"])
        F = np.asarray(rec.get("front_f", []), dtype=float).reshape(-1, 2)
        if len(F):
            by_algo.setdefault(algo, []).append(F)

    for algo, fronts in _ordered(by_algo):
        st = algo_style(algo)
        for F in fronts:
            Fs = F[np.argsort(F[:, 0])]
            ax.plot(Fs[:, 0], Fs[:, 1], color=st["color"], alpha=0.25, linewidth=0.6)
        union_nd = pareto_front(np.vstack(fronts))
        union_nd = union_nd[np.argsort(union_nd[:, 0])]
        plot_series(ax, union_nd[:, 0], union_nd[:, 1], st)

    if ref_f is not None and len(ref_f):
        rs = ref_f[np.argsort(ref_f[:, 0])]
        ax.plot(rs[:, 0], rs[:, 1], color="#4D4D4D", linestyle=":", linewidth=1.0, label="Fronteira de referência")

    for name, (f_vec, _, algo, seed) in anchors.items():
        short = name.split(" (")[0]
        ax.plot(
            [f_vec[0]],
            [f_vec[1]],
            linestyle="none",
            clip_on=False,
            marker=ANCHOR_MARKERS[short],
            markersize=MARKER_SIZE + 1.5,
            markerfacecolor="white",
            markeredgecolor="#111111",
            markeredgewidth=MARKER_EDGE,
            zorder=6,
            label=f"{anchor_short_name(name)} [{algo_label(algo)}]",
        )

    ax.set_xlabel("Tempo médio de espera, $Z_1$ (min)")
    ax.set_ylabel("Quilometragem total da frota, $Z_2$ (km)")
    ax.margins(x=0.04, y=0.04)
    style_axes(ax)
    ax.legend(loc="best", frameon=False)
    return save_figure(fig, out_dir, "fig1_pareto_fronts")


def hv_curves(records, ref, n_points=40):
    """``{algoritmo: (x, curvas)}``: HV (referência fixa) x simulações reais, uma curva por semente.

    ``x`` vai de 1 ao MENOR orçamento próprio entre as sementes do algoritmo (todas as curvas têm dado
    em todo o intervalo; um SG com metade do orçamento simplesmente termina antes).
    """
    by_algo = {}
    for rec in records:
        if rec.get("eval_log"):
            by_algo.setdefault(canonical_algo(rec["algorithm"]), []).append(rec)
    out = {}
    for algo, recs in by_algo.items():
        top = max(1, min(_own_budget(r) for r in recs))
        x = np.unique(np.linspace(1, top, n_points).round().astype(int))
        out[algo] = (x, np.vstack([hv_curve(r["eval_log"], ref, x) for r in recs]))
    return out


def _feasible_curves(records, n_points=40):
    """``{algoritmo: (x, curvas)}``: fração viável entre as simulações REAIS (acumulada) x nº de simulações."""
    by_algo = {}
    for rec in records:
        log = rec.get("eval_log")
        if not log:
            continue
        b = _own_budget(rec)
        new, prev = [], 0
        for r in log:                                    # requisição repetida não é simulação nova
            if r["n_sim"] > prev:
                new.append(r["cls"] == "feasible")
                prev = r["n_sim"]
        new = np.asarray(new[:b], dtype=float)
        by_algo.setdefault(canonical_algo(rec["algorithm"]), []).append(np.cumsum(new) / np.arange(1, len(new) + 1))
    out = {}
    for algo, curves in by_algo.items():
        top = max(1, min(len(c) for c in curves))
        x = np.unique(np.linspace(1, top, n_points).round().astype(int))
        out[algo] = (x, np.vstack([c[x - 1] for c in curves]))
    return out


def plot_convergence(records, out_dir, ref=None):
    """Figura 2. Com ``eval_log`` e referência fixa: (a) HV x simulações reais (mediana e IQR entre
    sementes) e (b) viabilidade entre as simuladas. Sem eles (arquivos antigos): o gráfico antigo, com
    o eixo rotulado como avaliações pedidas, porque nesse caso a contagem real não existe."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    modern = ref is not None and bool(records) and all(rec.get("eval_log") for rec in records)

    if modern:
        for algo, (x, curves) in _ordered(hv_curves(records, ref)):
            st = algo_style(algo)
            med = np.median(curves, axis=0)
            plot_series(ax1, x, med, st, n_markers=5)
            if len(curves) > 1:
                ax1.fill_between(x, np.percentile(curves, 25, axis=0), np.percentile(curves, 75, axis=0),
                                 color=st["color"], alpha=0.10, linewidth=0)
        for algo, (x, curves) in _ordered(_feasible_curves(records)):
            st = algo_style(algo)
            med = 100.0 * np.median(curves, axis=0)
            plot_series(ax2, x, med, st, n_markers=5)
            if len(curves) > 1:
                ax2.fill_between(x, 100.0 * np.percentile(curves, 25, axis=0), 100.0 * np.percentile(curves, 75, axis=0),
                                 color=st["color"], alpha=0.10, linewidth=0)
        ax1.set_xlabel("Simulações reais distintas (nº)")
        ax1.set_ylabel("Hipervolume (referência fixa)")
        ax1.set_title("(a) HV × simulações (mediana, IQR)")
        ax2.set_xlabel("Simulações reais distintas (nº)")
        ax2.set_ylabel("Viáveis entre as simuladas (%)")
        ax2.set_title("(b) Viabilidade entre as simuladas")
        ax2.set_ylim(0.0, 105.0)
        for ax in (ax1, ax2):
            style_axes(ax)
        fig.tight_layout()
        shared_legend(fig, ax1)
        return save_figure(fig, out_dir, "fig2_convergence_evals")

    by_algo = {}
    for rec in records:
        algo = canonical_algo(rec["algorithm"])
        gs = rec.get("gen_summary", [])
        if not gs:
            continue
        cum_evals = np.cumsum([int(g["n_eval"]) for g in gs], dtype=float)
        best_z1 = []
        cur_best = np.inf
        for g in gs:
            val = g.get("min_z1")
            if val is not None and np.isfinite(val):
                cur_best = min(cur_best, float(val))
            best_z1.append(cur_best)
        cum_feas = np.cumsum([int(g["n_feasible"]) for g in gs], dtype=float) / np.maximum(cum_evals, 1.0)
        by_algo.setdefault(algo, []).append((cum_evals, np.asarray(best_z1, dtype=float), cum_feas))

    for algo, series_list in _ordered(by_algo):
        st = algo_style(algo)
        max_x = max(s[0][-1] for s in series_list)
        min_x = min(s[0][0] for s in series_list)
        grid_x = np.linspace(min_x, max_x, 40)

        z1_mat, feas_mat = [], []
        for x_pts, z1_pts, feas_pts in series_list:
            finite_mask = np.isfinite(z1_pts)
            if np.any(finite_mask):
                z1_interp = np.interp(grid_x, x_pts[finite_mask], z1_pts[finite_mask])
                z1_mat.append(z1_interp)
            feas_mat.append(np.interp(grid_x, x_pts, feas_pts))

        if z1_mat:
            z1_arr = np.vstack(z1_mat)
            m1, s1 = z1_arr.mean(axis=0), z1_arr.std(axis=0)
            plot_series(ax1, grid_x, m1, st, n_markers=5)
            if len(z1_mat) > 1:
                ax1.fill_between(grid_x, m1 - s1, m1 + s1, color=st["color"], alpha=0.10, linewidth=0)

        feas_arr = np.vstack(feas_mat)
        mf, sf = 100.0 * feas_arr.mean(axis=0), 100.0 * feas_arr.std(axis=0)
        plot_series(ax2, grid_x, mf, st, n_markers=5)
        if len(feas_mat) > 1:
            ax2.fill_between(
                grid_x, np.maximum(0.0, mf - sf), np.minimum(100.0, mf + sf), color=st["color"], alpha=0.10, linewidth=0
            )

    # sem eval_log não há como separar simulações reais de requisições repetidas: o eixo diz o que é
    ax1.set_xlabel("Avaliações pedidas (nº; formato antigo)")
    ax1.set_ylabel("Melhor $Z_1$ viável acumulado (min)")
    ax1.set_title("(a) Convergência de $Z_1$")

    ax2.set_xlabel("Avaliações pedidas (nº; formato antigo)")
    ax2.set_ylabel("Taxa de viabilidade acumulada (%)")
    ax2.set_ylim(0.0, 105.0)
    ax2.set_title("(b) Viabilidade ao longo do orçamento")

    for ax in (ax1, ax2):
        style_axes(ax)
    fig.tight_layout()
    shared_legend(fig, ax1)
    return save_figure(fig, out_dir, "fig2_convergence_evals")


def plot_surrogate_parity(dataset_path, out_dir, seed=42, k_folds=5, scenario_dir=None, runs_dir=None):
    ref_pt = None
    if runs_dir is not None:
        base_json = Path(runs_dir) / "baseline.json"
        if base_json.exists():
            ref_pt = json.loads(base_json.read_text(encoding="utf-8")).get("pt_users")
    base = None
    if scenario_dir is not None:
        sc = Path(scenario_dir)
        if (sc / "schedule.xml").exists() and (sc / "vehicles.xml").exists():
            base = Baseline(sc / "schedule.xml", sc / "vehicles.xml")

    X, Y, groups = load_dataset_jsonl(dataset_path, ref_pt_users=ref_pt, base=base, return_groups=True)
    if len(X) < 4:
        return None

    uniq_groups = len(set(groups))
    if uniq_groups >= 2 and uniq_groups < len(X):
        # Evita vazamento entre sementes do mesmo fenótipo usando GroupKFold
        splitter = GroupKFold(n_splits=min(max(2, int(k_folds)), uniq_groups)).split(X, Y, groups)
    else:
        n_splits = min(max(2, int(k_folds)), len(X))
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X)
    oof_mean = np.zeros_like(Y, dtype=float)
    oof_std = np.zeros_like(Y, dtype=float)

    for f_idx, (tr_idx, val_idx) in enumerate(splitter):
        ens = SurrogateEnsemble(n_models=5, epochs=250, seed=seed + f_idx + 1)
        ens.fit(X[tr_idx], Y[tr_idx])
        oof_mean[val_idx], oof_std[val_idx] = ens.predict(X[val_idx])

    reg_metrics = evaluate_regression(Y, oof_mean)
    panels = (
        ("(a) $Z_1$ — espera média", "min"),
        ("(b) Score médio", "utils"),
        ("(c) Cobertura relativa", "adim."),
    )
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0))

    for j, (ax, name, (title, unit)) in enumerate(zip(axes, TARGET_NAMES, panels)):
        yt = Y[:, j]
        yp = oof_mean[:, j]
        ys = oof_std[:, j]
        lo = float(min(yt.min(), yp.min()))
        hi = float(max(yt.max(), yp.max()))
        pad = 0.05 * max(hi - lo, 1e-3)

        ax.errorbar(
            yt,
            yp,
            yerr=ys,
            fmt="o",
            markersize=3.5,
            markeredgewidth=0,
            color="#1F4E79",
            ecolor="#1F4E79",
            elinewidth=0.5,
            capsize=0,
            alpha=0.8,
        )
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="#4D4D4D", linestyle="--", linewidth=0.8)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(f"Simulado ({unit})")
        ax.set_ylabel(f"Previsto ({unit})")
        ax.set_title(title)
        style_axes(ax)

        m = reg_metrics[name]
        box_txt = f"R² = {m['r2']:.3f}\nMAE = {m['mae']:.4f}\nSpearman = {m['spearman']:.3f}"
        ax.text(
            0.04,
            0.96,
            box_txt,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.5,
            bbox={"boxstyle": "square,pad=0.3", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
        )

    fig.tight_layout(w_pad=1.5)
    pdf_file, png_file = save_figure(fig, out_dir, "fig3_surrogate_parity")
    return pdf_file, png_file, reg_metrics


def _effective_n(geno_or_y, n=None, mask=None):
    if isinstance(geno_or_y, dict):
        if "M" in geno_or_y:
            mat = np.asarray(geno_or_y["M"], dtype=int)
            y_arr, n_arr = (mat[:, 0] != 0).astype(int), mat[:, 1:]
        else:
            y_arr = (np.asarray(geno_or_y["y"]) != 0).astype(int)
            n_arr = np.asarray(geno_or_y["n"], dtype=int)
    else:
        y_arr = (np.asarray(geno_or_y) != 0).astype(int)
        n_arr = np.asarray(n, dtype=int)
    n_eff = y_arr[:, None] * n_arr
    if mask is not None and mask.shape == n_eff.shape:
        n_eff = np.where(mask, n_eff, 0)
    return n_eff


def plot_fleet_decomposition(anchors, scenario_dir, dataset_path, out_dir):
    if not anchors:
        return None

    mask = None
    base_n = None
    route_labels = None
    group_map = None
    sc = Path(scenario_dir)
    if (sc / "schedule.xml").exists() and (sc / "vehicles.xml").exists():
        base = Baseline(sc / "schedule.xml", sc / "vehicles.xml")
        first_geno = next(iter(anchors.values()))[1]
        geno_n = _effective_n(first_geno)
        if geno_n.shape == base.mask.shape:
            mask = base.mask
            base_n = np.where(mask, base.n_base, 0)
            route_labels = [str(x) for x in base.route_ids]
            if base.R > 20:
                # Com muitas rotas (ex.: 1463), agrega o painel (a) por itinerário/descrição para legibilidade
                groups = {}
                for r, meta in enumerate(base.routes):
                    key = meta.description or meta.line_id
                    groups.setdefault(key, []).append(r)
                group_map = sorted(groups.items())
    if base_n is None and Path(dataset_path).exists():
        first_line = Path(dataset_path).read_text(encoding="utf-8").splitlines()[0]
        rec0 = json.loads(first_line)
        base_n = _effective_n(rec0["y"], rec0["n_eff"])

    series = {}
    if base_n is not None:
        series["Baseline"] = base_n
    for label, (_, geno, _, _) in anchors.items():
        series[anchor_short_name(label)] = _effective_n(geno, mask=mask)

    first_mat = next(iter(series.values()))
    R, H = first_mat.shape
    if group_map is not None:
        bar_labels = [k.replace("line:", "") for k, _ in group_map]
        panel_a_title = "(a) Alocação total por itinerário"
        panel_a_xlabel = "Itinerário / rota"
        series_a = {name: np.array([mat[idxs].sum() for _, idxs in group_map]) for name, mat in series.items()}
    else:
        if route_labels is None or len(route_labels) != R:
            route_labels = [f"R{i + 1}" for i in range(R)]
        bar_labels = [str(lbl).replace("line_", "") for lbl in route_labels]
        panel_a_title = "(a) Alocação total por rota"
        panel_a_xlabel = "Rota de ônibus"
        series_a = {name: mat.sum(axis=1) for name, mat in series.items()}
    band_labels = [f"Faixa {h + 1}" for h in range(H)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    names = list(series.keys())
    width = 0.8 / max(len(names), 1)
    bar_style = {"edgecolor": "#333333", "linewidth": 0.4}

    x_routes = np.arange(len(bar_labels))
    for idx, name in enumerate(names):
        offset = (idx - (len(names) - 1) / 2.0) * width
        ax1.bar(
            x_routes + offset, series_a[name], width=width, color=BAR_COLORS[idx % len(BAR_COLORS)], label=name, **bar_style
        )
    ax1.set_xticks(x_routes)
    ax1.set_xticklabels(bar_labels, rotation=45, ha="right")
    ax1.set_xlabel(panel_a_xlabel)
    ax1.set_ylabel("Frota alocada (nº de veículos)")
    ax1.set_title(panel_a_title)

    x_bands = np.arange(H)
    for idx, name in enumerate(names):
        mat = series[name]
        offset = (idx - (len(names) - 1) / 2.0) * width
        ax2.bar(
            x_bands + offset, mat.sum(axis=0), width=width, color=BAR_COLORS[idx % len(BAR_COLORS)], label=name, **bar_style
        )
    ax2.set_xticks(x_bands)
    ax2.set_xticklabels(band_labels)
    ax2.set_xlabel("Faixa horária")
    ax2.set_ylabel("Frota alocada (nº de veículos)")
    ax2.set_title("(b) Perfil temporal da frota")

    for ax in (ax1, ax2):
        style_axes(ax, grid_axis="y")
        ax.grid(False, axis="x")
    fig.tight_layout()
    shared_legend(fig, ax1)
    return save_figure(fig, out_dir, "fig4_fleet_decomposition")


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="runs/mock_opt", help="diretório com os arquivos opt_*_seed*.json")
    p.add_argument("--scenario", default="scenario", help="diretório do cenário baseline")
    p.add_argument("--dataset", default=None, help="caminho opcional para dataset.jsonl")
    p.add_argument("--out-dir", default=None, help="diretório de saída das figuras e tabelas")
    p.add_argument("--algos", nargs="+", default=None, help="filtro opcional de algoritmos (nsga2 moead sg-nsga2 sg-moead)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--reference", default=None, help="reference.json (padrão: <runs>/reference.json)")
    p.add_argument("--freeze-ref-front", action="store_true",
                   help="congela a fronteira de referência do IGD com TODAS as execuções de --runs (rode uma vez, com a campanha completa)")
    p.add_argument("--refresh-ref-front", action="store_true",
                   help="refaz a fronteira congelada (o IGD de análises anteriores deixa de ser comparável)")
    p.add_argument("--budgets", nargs="+", default=["own", "common"],
                   help="orçamentos (simulações reais) dos testes: own = o de cada execução; common = o menor entre elas; ou um número")
    p.add_argument("--paired", action="store_true", help="Wilcoxon pareado por semente em vez de Mann–Whitney")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--validated", action="store_true",
                   help="usa as fronteiras reavaliadas por tools/validate_fronts.py (val_*.json) em vez das da busca")
    return p.parse_args(argv)


def _print_tests(views):
    for label, rows in views.items():
        print(f"\n=== Testes estatísticos | orçamento: {label} ===")
        for r in rows:
            mark = f"melhor: {algo_label(r['a'] if r['melhor'] == 'a' else r['b'])}" if r["melhor"] else "sem diferença significativa"
            print(f"  [{r['metric'].upper()}] {r['a_label']} × {r['b_label']} (n={r['n_a']}/{r['n_b']}): "
                  f"p={r['p']:.4f}, p_Holm={r['p_holm']:.4f}, A12={r['a12']:.3f} ({r['efeito']}) -> {mark}")
        weak = [r for r in rows if r["min_p"] > 0.05 + 1e-12]
        if weak:
            print(f"  AVISO: com n={weak[0]['n_a']}/{weak[0]['n_b']} execuções o menor p possível é {weak[0]['min_p']:.3f} (> 0,05): "
                  "o teste não consegue indicar diferença significativa. Use mais sementes.")


def main(argv=None):
    args = parse(argv)
    configure_matplotlib()
    runs_dir = Path(args.runs)
    out_dir = Path(args.out_dir) if args.out_dir else runs_dir / "figures"
    dataset_path = Path(args.dataset) if args.dataset else runs_dir / "dataset.jsonl"
    ref_path = Path(args.reference) if args.reference else runs_dir / "reference.json"

    algos = [a.lower() for a in args.algos] if args.algos else None
    records = load_opt_results(runs_dir, algos=algos)
    if not records:
        sys.exit(f"Nenhum arquivo opt_*_seed*.json encontrado em {runs_dir}")

    ref = load_reference(runs_dir, args.reference)
    if ref is None:
        print("AVISO: reference.json não encontrado. HV e IGD usam a união das fronteiras DESTE conjunto como "
              "referência (móvel): mudam conforme os algoritmos comparados e não são comparáveis entre análises.")
    else:
        everything = load_opt_results(runs_dir)          # congelar usa TODAS as execuções, mesmo com --algos
        names = {f"{r['algorithm']}:{r['seed']}" for r in everything}
        if args.freeze_ref_front or args.refresh_ref_front:
            if ref.ref_front and not args.refresh_ref_front:
                print("Fronteira de referência já congelada; use --refresh-ref-front para refazê-la.")
            else:
                ref = freeze_reference_front(ref, {f"{r['algorithm']}:{r['seed']}": run_front(r) for r in everything})
                ref.save(ref_path)
                print(f"Fronteira de referência congelada em {ref_path} ({len(ref.ref_front)} pontos, {len(names)} execuções).")
        elif ref.ref_front:
            novas = names - set(ref.ref_front_runs)
            if novas:
                print(f"AVISO: {len(novas)} execução(ões) não estavam na fronteira congelada; o IGD delas é comparado a uma "
                      "referência que não as inclui. Use --refresh-ref-front se quiser refazê-la.")
        else:
            print("IGD indisponível: a fronteira de referência ainda não foi congelada (use --freeze-ref-front ao fim da campanha).")

    if args.validated:
        n_val = attach_validation(records, runs_dir)
        records = [r for r in records if r.get("validated_front_f") is not None]
        if not records:
            sys.exit(f"--validated: nenhum val_*.json em {runs_dir} (rode tools/validate_fronts.py)")
        print(f"Usando fronteiras REVALIDADAS com sementes independentes ({n_val} execuções).")

    per_run, grouped, ref_f, ideal, nadir = compute_summary(records, ref=ref, validated=args.validated)
    export_summary_tables(per_run, grouped, out_dir)

    print("=== Resumo Estatístico Agregado (cada execução no seu orçamento de simulações reais) ===")
    for algo, row in grouped.items():
        print(
            f"{row['label']:10s} (n={row['n_seeds']}) | "
            f"Sims={row['n_sim_mean']:.1f} | "
            f"HV={row['hv_mean']:.4f}±{row['hv_std']:.4f} (mediana {row['hv_median']:.4f}) | "
            f"IGD={row['igd_mean']:.4f}±{row['igd_std']:.4f} | "
            f"Viável/simulado={row['feasible_given_simulated_mean']:.3f} | "
            f"CV={row['mean_cv_mean']:.4f}"
        )

    views = {}
    for label, b in resolve_budgets(args.budgets, records):
        per_run_b, _, _, _, _ = compute_summary(records, ref=ref, budget=b, validated=args.validated)
        views[label] = statistical_tests(per_run_b, paired=args.paired, alpha=args.alpha)
    export_statistical_tests(views, out_dir)
    _print_tests(views)

    anchors = select_anchor_solutions(records, ideal, nadir) if ideal is not None and not args.validated else {}
    f1 = plot_pareto_fronts(records, ref_f, anchors, out_dir)
    f2 = plot_convergence(records, out_dir, ref=ref)
    f3 = plot_surrogate_parity(dataset_path, out_dir, seed=args.seed, scenario_dir=args.scenario, runs_dir=runs_dir)
    f4 = plot_fleet_decomposition(anchors, args.scenario, dataset_path, out_dir)

    print(f"\nArquivos salvos em {out_dir}:")
    print(f"  - Tabela agregada: {out_dir / 'aggregated_metrics.csv'}")
    print(f"  - Testes estatísticos: {out_dir / 'statistical_tests.csv'}")
    print(f"  - Figura 1 (Pareto): {f1[0].name}, {f1[1].name}")
    print(f"  - Figura 2 (HV × simulações): {f2[0].name}, {f2[1].name}")
    if f3 is not None:
        m = f3[2]
        print(
            f"  - Figura 3 (Substituto): {f3[0].name}, {f3[1].name} "
            f"[R2={m['mean_r2']:.3f}, MAE={m['mean_mae']:.4f}, Spearman={m['mean_spearman']:.3f}]"
        )
    if f4 is not None:
        print(f"  - Figura 4 (Frota): {f4[0].name}, {f4[1].name}")


if __name__ == "__main__":
    main()
