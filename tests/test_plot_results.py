"""Testes da agregação estatística e geração das 4 figuras em tools/plot_results.py."""
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.text import Text
from PIL import Image

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE.parent / "tools")]

import plot_results as PR  # noqa: E402
from make_scenario import build  # noqa: E402

ROTULOS = ["NSGA-II", "MOEA/D", "SG-NSGA-II", "SG-MOEA/D"]
STEMS = ("fig1_pareto_fronts", "fig2_convergence_evals", "fig3_surrogate_parity", "fig4_fleet_decomposition")
PROIBIDOS = ("SAEA", "MLP", "NSGA2", "MOEAD", "NSGA-2")


def _mock_opt_json(algo, seed, front_pts, evals=40):
    genos = [{"y": [1, 1, 1, 1], "n": [[3 + i, 2, 2]] * 4} for i in range(len(front_pts))]
    gs = [
        {"gen": g, "n_eval": evals // 4, "n_feasible": max(1, evals // 5), "min_z1": float(front_pts[-1][0] + 0.5 - 0.1 * g)}
        for g in range(4)
    ]
    return {
        "algorithm": algo,
        "seed": seed,
        "pop_size": 10,
        "n_gen": 3,
        "runtime_s": 0.5,
        "n_evaluations": evals,
        "n_feasible": int(0.9 * evals),
        "feasibility_rate": 0.9,
        "mean_cv": 0.002,
        "front_f": [list(p) for p in front_pts],
        "front_genotypes": genos,
        "gen_summary": gs,
    }


def _write_runs(runs_dir, with_dataset=True):
    runs_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("nsga2", 1, [(4.5, 7800.0), (5.0, 7200.0), (5.8, 6700.0)], 40),
        ("nsga2", 2, [(4.4, 7900.0), (5.1, 7150.0), (5.9, 6650.0)], 40),
        ("moead", 1, [(4.6, 7700.0), (5.2, 7100.0), (5.7, 6750.0)], 40),
        ("moead", 2, [(4.5, 7850.0), (5.3, 7050.0), (6.0, 6600.0)], 40),
        ("sg-nsga2", 1, [(4.3, 7750.0), (4.9, 7100.0), (5.6, 6600.0)], 20),
        ("sg-nsga2", 2, [(4.35, 7700.0), (5.0, 7080.0), (5.5, 6650.0)], 20),
        ("sg-moead", 1, [(4.35, 7720.0), (4.95, 7090.0), (5.55, 6620.0)], 20),
        ("sg-moead", 2, [(4.4, 7680.0), (5.05, 7060.0), (5.65, 6640.0)], 20),
    ]
    for algo, seed, pts, evals in specs:
        (runs_dir / f"opt_{algo}_seed{seed}.json").write_text(json.dumps(_mock_opt_json(algo, seed, pts, evals)))

    if not with_dataset:
        return
    rng = np.random.default_rng(42)
    lines = []
    for idx in range(15):
        n_eff = rng.integers(1, 10, size=(4, 3)).tolist()
        tot = sum(sum(r) for r in n_eff)
        wait = 4.0 + 120.0 / max(tot, 1)
        score = -45.0 - 0.3 * wait
        lines.append(
            json.dumps(
                {
                    "key": f"k{idx}",
                    "seed": 4711,
                    "y": [1] * 4,
                    "n_eff": n_eff,
                    "z2_km": float(50.0 * tot),
                    "sim": {"avg_wait": wait, "avg_score": score, "n_agents": 500, "pt_users": 480 + (idx % 20)},
                }
            )
        )
    (runs_dir / "dataset.jsonl").write_text("\n".join(lines) + "\n")


def _run_main_capturando_figuras(argv):
    """Executa ``PR.main`` interceptando as figuras antes de ``save_figure`` fechá-las."""
    capturadas = {}
    original = PR.save_figure

    def espiao(fig, out_dir, stem):
        capturadas[stem] = {
            "axes": list(fig.axes),
            "legendas": [[t.get_text() for t in leg.get_texts()] for leg in fig.legends]
            + [[t.get_text() for t in ax.get_legend().get_texts()] for ax in fig.axes if ax.get_legend()],
            "textos": [t.get_text() for t in fig.findobj(Text)],
            "linhas": [ln for ax in fig.axes for ln in ax.get_lines()],
        }
        return original(fig, out_dir, stem)

    PR.save_figure = espiao
    try:
        PR.main(argv)
    finally:
        PR.save_figure = original
    return capturadas


def test_plot_results_gera_tabelas_e_quatro_figuras_com_quatro_algoritmos(tmp_path):
    sc = build(tmp_path / "sc")
    runs_dir = tmp_path / "runs"
    _write_runs(runs_dir)
    out_dir = tmp_path / "figs"

    capturadas = _run_main_capturando_figuras(["--runs", str(runs_dir), "--scenario", str(sc), "--out-dir", str(out_dir)])

    assert (out_dir / "aggregated_metrics.json").exists()
    assert (out_dir / "aggregated_metrics.csv").exists()
    for stem in STEMS:
        assert (out_dir / f"{stem}.pdf").exists()
        assert (out_dir / f"{stem}.png").exists()
        assert stem in capturadas

    with open(out_dir / "aggregated_metrics.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["algorithm"] for r in rows] == ["nsga2", "moead", "sg-nsga2", "sg-moead"]
    assert [r["label"] for r in rows] == ROTULOS
    assert all(int(r["n_seeds"]) == 2 for r in rows)

    payload = json.loads((out_dir / "aggregated_metrics.json").read_text())
    assert [a["label"] for a in payload["aggregated"]] == ROTULOS
    assert {r["label"] for r in payload["per_run"]} == set(ROTULOS)

    assert capturadas["fig1_pareto_fronts"]["legendas"][0][:4] == ROTULOS
    assert capturadas["fig2_convergence_evals"]["legendas"][0] == ROTULOS
    for stem, info in capturadas.items():
        for texto in info["textos"]:
            for proibido in PROIBIDOS:
                assert proibido not in texto, (stem, texto)


def test_nomes_de_exibicao_dos_algoritmos():
    assert {k: v["label"] for k, v in PR.ALGO_STYLE.items()} == {
        "nsga2": "NSGA-II",
        "moead": "MOEA/D",
        "sg-nsga2": "SG-NSGA-II",
        "sg-moead": "SG-MOEA/D",
    }
    assert PR.canonical_algo("SAEA") == "sg-nsga2"
    assert PR.canonical_algo("sg-moead") == "sg-moead"


def test_saea_legado_e_exibido_como_sg_nsga2(tmp_path):
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    (runs_dir / "opt_saea_seed1.json").write_text(
        json.dumps(_mock_opt_json("saea", 1, [(4.3, 7750.0), (4.9, 7100.0), (5.6, 6600.0)], evals=20))
    )
    (runs_dir / "opt_nsga2_seed1.json").write_text(
        json.dumps(_mock_opt_json("nsga2", 1, [(4.5, 7800.0), (5.0, 7200.0), (5.8, 6700.0)], evals=40))
    )
    records = PR.load_opt_results(runs_dir)
    assert [r["algorithm"] for r in records] == ["nsga2", "sg-nsga2"]
    only_sg = PR.load_opt_results(runs_dir, algos=["sg-nsga2"])
    assert [r["algorithm"] for r in only_sg] == ["sg-nsga2"]
    per_run, grouped, *_ = PR.compute_summary(records)
    assert [r["label"] for r in per_run] == ["NSGA-II", "SG-NSGA-II"]
    assert list(grouped) == ["nsga2", "sg-nsga2"]


def test_estilo_cientifico_dos_graficos(tmp_path):
    sc = build(tmp_path / "sc")
    runs_dir = tmp_path / "runs"
    _write_runs(runs_dir)

    capturadas = _run_main_capturando_figuras(
        ["--runs", str(runs_dir), "--scenario", str(sc), "--out-dir", str(tmp_path / "figs")]
    )

    assert plt.rcParams["axes.linewidth"] == 0.8
    assert plt.rcParams["legend.frameon"] is False
    assert plt.rcParams["savefig.dpi"] == 300

    for stem, info in capturadas.items():
        for ax in info["axes"]:
            assert not ax.spines["top"].get_visible(), stem
            assert not ax.spines["right"].get_visible(), stem
            assert ax.spines["left"].get_linewidth() == 0.8 and ax.spines["bottom"].get_linewidth() == 0.8
            tick_labels = ax.get_xticklabels() + ax.get_yticklabels()
            assert all(9 <= t.get_fontsize() <= 11 for t in tick_labels if t.get_text()), stem
            assert 9 <= ax.xaxis.label.get_fontsize() <= 11
            if stem != "fig4_fleet_decomposition":
                grade = ax.xaxis.get_gridlines()[0]
                assert grade.get_linestyle() == "--"
                assert grade.get_linewidth() == 0.5
                assert grade.get_alpha() == 0.25
            assert ax.get_xlabel() and ax.get_ylabel()

    series = [
        ln for stem in ("fig1_pareto_fronts", "fig2_convergence_evals") for ln in capturadas[stem]["linhas"]
        if ln.get_label() in ROTULOS
    ]
    assert len(series) == 4 + 4 + 4
    for ln in series:
        assert 1.2 <= ln.get_linewidth() <= 1.5
        assert 5 <= ln.get_markersize() <= 6
        assert ln.get_markeredgewidth() == 0.6

    fig1 = {ln.get_label(): ln for ln in capturadas["fig1_pareto_fronts"]["linhas"] if ln.get_label() in ROTULOS}
    assert {ln.get_marker() for ln in fig1.values()} == {"o", "s", "^", "D"}
    assert len({ln.get_color() for ln in fig1.values()}) == 4
    assert fig1["NSGA-II"].get_linestyle() == "-" and fig1["MOEA/D"].get_linestyle() == "-"
    assert fig1["SG-NSGA-II"].get_linestyle() == "--" and fig1["SG-MOEA/D"].get_linestyle() == "--"
    assert all(isinstance(ln, Line2D) for ln in fig1.values())


def test_exportacao_pdf_vetorial_e_png_300_dpi(tmp_path):
    sc = build(tmp_path / "sc")
    runs_dir = tmp_path / "runs"
    _write_runs(runs_dir)
    out_dir = tmp_path / "figs"
    PR.main(["--runs", str(runs_dir), "--scenario", str(sc), "--out-dir", str(out_dir)])

    for stem in STEMS:
        assert (out_dir / f"{stem}.pdf").read_bytes()[:5] == b"%PDF-"
        with Image.open(out_dir / f"{stem}.png") as img:
            dpi = img.info.get("dpi")
            assert dpi is not None and round(dpi[0]) == 300 and round(dpi[1]) == 300
            assert img.width > 600 and img.height > 400


def test_plot_results_sem_dataset_omite_figura_do_substituto(tmp_path):
    sc = build(tmp_path / "sc")
    runs_dir = tmp_path / "runs"
    _write_runs(runs_dir, with_dataset=False)
    out_dir = tmp_path / "figs"
    PR.main(["--runs", str(runs_dir), "--scenario", str(sc), "--out-dir", str(out_dir)])

    assert (out_dir / "fig1_pareto_fronts.png").exists()
    assert (out_dir / "fig2_convergence_evals.png").exists()
    assert not (out_dir / "fig3_surrogate_parity.png").exists()
