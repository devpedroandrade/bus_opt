"""Testes da agregação estatística e geração das 4 figuras em tools/plot_results.py."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE.parent / "tools")]

import plot_results as PR  # noqa: E402
from make_scenario import build  # noqa: E402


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


def test_plot_results_gera_tabelas_e_quatro_figuras(tmp_path):
    sc = build(tmp_path / "sc")
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()

    (runs_dir / "opt_nsga2_seed1.json").write_text(
        json.dumps(_mock_opt_json("nsga2", 1, [(4.5, 7800.0), (5.0, 7200.0), (5.8, 6700.0)], evals=40))
    )
    (runs_dir / "opt_nsga2_seed2.json").write_text(
        json.dumps(_mock_opt_json("nsga2", 2, [(4.4, 7900.0), (5.1, 7150.0), (5.9, 6650.0)], evals=40))
    )
    (runs_dir / "opt_saea_seed1.json").write_text(
        json.dumps(_mock_opt_json("saea", 1, [(4.3, 7750.0), (4.9, 7100.0), (5.6, 6600.0)], evals=20))
    )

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

    out_dir = tmp_path / "figs"
    PR.main(["--runs", str(runs_dir), "--scenario", str(sc), "--out-dir", str(out_dir)])

    assert (out_dir / "aggregated_metrics.json").exists()
    assert (out_dir / "aggregated_metrics.csv").exists()
    for stem in (
        "fig1_pareto_fronts",
        "fig2_convergence_evals",
        "fig3_surrogate_parity",
        "fig4_fleet_decomposition",
    ):
        assert (out_dir / f"{stem}.pdf").exists()
        assert (out_dir / f"{stem}.png").exists()