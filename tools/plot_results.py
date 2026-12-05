"""Análise estatística e geração de figuras (PDF + PNG 300 DPI) para o bus_opt."""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]

from decoder import Baseline  # noqa: E402
from metrics import hypervolume_2d, igd, nondominated, normalize, pareto_front, reference_front  # noqa: E402
from optimizers import ALGO_LABELS, algo_label  # noqa: E402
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


def compute_summary(records, hv_ref=(1.1, 1.1)):
    fronts = []
    for rec in records:
        arr = np.asarray(rec.get("front_f", []), dtype=float).reshape(-1, 2)
        if len(arr):
            fronts.append(arr)

    if not fronts:
        return [], {}, None, None, None

    ref_f = reference_front(*fronts)
    ideal = ref_f.min(axis=0)
    nadir = ref_f.max(axis=0)
    ref_norm = normalize(ref_f, ideal, nadir)

    per_run = []
    for rec in records:
        F = np.asarray(rec.get("front_f", []), dtype=float).reshape(-1, 2)
        if len(F):
            Fn = pareto_front(normalize(F, ideal, nadir))
            hv_val = hypervolume_2d(Fn, hv_ref)
            igd_val = igd(Fn, ref_norm)
        else:
            hv_val = 0.0
            igd_val = float("inf")

        per_run.append(
            {
                "algorithm": str(rec["algorithm"]).lower(),
                "label": algo_label(rec["algorithm"]),
                "seed": int(rec["seed"]),
                "n_evaluations": int(rec["n_evaluations"]),
                "n_feasible": int(rec["n_feasible"]),
                "feasibility_rate": float(rec["feasibility_rate"]),
                "mean_cv": float(rec["mean_cv"]),
                "n_front": int(len(F)),
                "runtime_s": float(rec.get("runtime_s", 0.0)),
                "hv": float(hv_val),
                "igd": float(igd_val),
            }
        )

    grouped = {}
    metric_keys = ("n_evaluations", "hv", "igd", "feasibility_rate", "mean_cv", "n_front", "runtime_s")
    for algo in sorted({r["algorithm"] for r in per_run}, key=lambda a: (_algo_rank(a), a)):
        rows = [r for r in per_run if r["algorithm"] == algo]
        agg = {"algorithm": algo, "label": algo_label(algo), "n_seeds": len(rows)}
        for k in metric_keys:
            vals = np.asarray([r[k] for r in rows], dtype=float)
            finite = vals[np.isfinite(vals)]
            if len(finite):
                agg[f"{k}_mean"] = float(np.mean(finite))
                agg[f"{k}_std"] = float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0
                agg[f"{k}_median"] = float(np.median(finite))
            else:
                agg[f"{k}_mean"] = float("inf")
                agg[f"{k}_std"] = 0.0
                agg[f"{k}_median"] = float("inf")
        grouped[algo] = agg

    return per_run, grouped, ref_f, ideal, nadir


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


def plot_convergence(records, out_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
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

    ax1.set_xlabel("Avaliações reais no simulador (nº)")
    ax1.set_ylabel("Melhor $Z_1$ viável acumulado (min)")
    ax1.set_title("(a) Convergência de $Z_1$")

    ax2.set_xlabel("Avaliações reais no simulador (nº)")
    ax2.set_ylabel("Taxa de viabilidade acumulada (%)")
    ax2.set_ylim(0.0, 105.0)
    ax2.set_title("(b) Viabilidade ao longo do orçamento")

    for ax in (ax1, ax2):
        style_axes(ax)
    fig.tight_layout()
    shared_legend(fig, ax1)
    return save_figure(fig, out_dir, "fig2_convergence_evals")


def plot_surrogate_parity(dataset_path, out_dir, seed=42, k_folds=5):
    X, Y = load_dataset_jsonl(dataset_path)
    if len(X) < 4:
        return None

    n_splits = min(max(2, int(k_folds)), len(X))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_mean = np.zeros_like(Y, dtype=float)
    oof_std = np.zeros_like(Y, dtype=float)

    for f_idx, (tr_idx, val_idx) in enumerate(kf.split(X)):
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


def _effective_n(y, n, mask=None):
    y_arr = (np.asarray(y) != 0).astype(int)
    n_arr = np.asarray(n, dtype=int)
    n_eff = y_arr[:, None] * n_arr
    if mask is not None:
        n_eff = np.where(mask, n_eff, 0)
    return n_eff


def plot_fleet_decomposition(anchors, scenario_dir, dataset_path, out_dir):
    if not anchors:
        return None

    mask = None
    base_n = None
    line_labels = None
    sc = Path(scenario_dir)
    if (sc / "schedule.xml").exists() and (sc / "vehicles.xml").exists():
        base = Baseline(sc / "schedule.xml", sc / "vehicles.xml")
        mask = base.mask
        base_n = np.where(mask, base.n_base, 0)
        raw_ids = getattr(base, "line_ids", None) or getattr(base, "lines", None)
        if raw_ids is not None and len(raw_ids) == base.L:
            line_labels = [str(x) for x in raw_ids]
    elif Path(dataset_path).exists():
        first_line = Path(dataset_path).read_text(encoding="utf-8").splitlines()[0]
        rec0 = json.loads(first_line)
        base_n = _effective_n(rec0["y"], rec0["n_eff"])

    series = {}
    if base_n is not None:
        series["Baseline"] = base_n
    for label, (_, geno, _, _) in anchors.items():
        series[anchor_short_name(label)] = _effective_n(geno["y"], geno["n"], mask=mask)

    first_mat = next(iter(series.values()))
    L, H = first_mat.shape
    if line_labels is None:
        line_labels = [f"L{i + 1}" for i in range(L)]
    line_labels = [str(lbl).replace("line_", "") for lbl in line_labels]
    band_labels = [f"Faixa {h + 1}" for h in range(H)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    names = list(series.keys())
    width = 0.8 / max(len(names), 1)
    bar_style = {"edgecolor": "#333333", "linewidth": 0.4}

    x_lines = np.arange(L)
    for idx, name in enumerate(names):
        mat = series[name]
        offset = (idx - (len(names) - 1) / 2.0) * width
        ax1.bar(
            x_lines + offset, mat.sum(axis=1), width=width, color=BAR_COLORS[idx % len(BAR_COLORS)], label=name, **bar_style
        )
    ax1.set_xticks(x_lines)
    ax1.set_xticklabels(line_labels, rotation=45, ha="right")
    ax1.set_xlabel("Linha de ônibus")
    ax1.set_ylabel("Frota alocada (nº de veículos)")
    ax1.set_title("(a) Alocação total por linha")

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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", default="runs/mock_opt", help="diretório com os arquivos opt_*_seed*.json")
    p.add_argument("--scenario", default="scenario", help="diretório do cenário baseline")
    p.add_argument("--dataset", default=None, help="caminho opcional para dataset.jsonl")
    p.add_argument("--out-dir", default=None, help="diretório de saída das figuras e tabelas")
    p.add_argument("--algos", nargs="+", default=None, help="filtro opcional de algoritmos (nsga2 moead sg-nsga2 sg-moead)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    configure_matplotlib()
    runs_dir = Path(args.runs)
    out_dir = Path(args.out_dir) if args.out_dir else runs_dir / "figures"
    dataset_path = Path(args.dataset) if args.dataset else runs_dir / "dataset.jsonl"

    algos = [a.lower() for a in args.algos] if args.algos else None
    records = load_opt_results(runs_dir, algos=algos)
    if not records:
        sys.exit(f"Nenhum arquivo opt_*_seed*.json encontrado em {runs_dir}")

    per_run, grouped, ref_f, ideal, nadir = compute_summary(records)
    export_summary_tables(per_run, grouped, out_dir)

    print("=== Resumo Estatístico Agregado ===")
    for algo, row in grouped.items():
        print(
            f"{row['label']:10s} (n={row['n_seeds']}) | "
            f"Evals={row['n_evaluations_mean']:.1f} | "
            f"HV={row['hv_mean']:.4f}±{row['hv_std']:.4f} | "
            f"IGD={row['igd_mean']:.4f}±{row['igd_std']:.4f} | "
            f"Feas={row['feasibility_rate_mean']:.3f} | "
            f"CV={row['mean_cv_mean']:.4f}"
        )

    anchors = select_anchor_solutions(records, ideal, nadir) if ref_f is not None else {}
    f1 = plot_pareto_fronts(records, ref_f, anchors, out_dir)
    f2 = plot_convergence(records, out_dir)
    f3 = plot_surrogate_parity(dataset_path, out_dir, seed=args.seed)
    f4 = plot_fleet_decomposition(anchors, args.scenario, dataset_path, out_dir)

    print(f"\nArquivos salvos em {out_dir}:")
    print(f"  - Tabela agregada: {out_dir / 'aggregated_metrics.csv'}")
    print(f"  - Figura 1 (Pareto): {f1[0].name}, {f1[1].name}")
    print(f"  - Figura 2 (Convergência): {f2[0].name}, {f2[1].name}")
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