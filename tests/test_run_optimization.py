"""Testes da CLI tools/run_optimization.py em modo --mock (sem MATSim/Java)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]

import run_optimization as RO  # noqa: E402

TODOS = ["nsga2", "moead", "sg-nsga2", "sg-moead"]
ROTULOS = ["NSGA-II", "MOEA/D", "SG-NSGA-II", "SG-MOEA/D"]


def _argv(tmp_path, algo, *extra):
    return [
        "--mock", "--scenario", str(ROOT / "scenario"), "--runs", str(tmp_path / "runs"),
        "--algo", algo, "--pop-size", "6", "--n-gen", "3", "--seeds", "1", *extra,
    ]


def _ids_gerados(out_dir):
    return sorted(p.name[len("opt_"):-len("_seed1.json")] for p in out_dir.glob("opt_*_seed1.json"))


def test_cli_all_roda_os_quatro_algoritmos_e_grava_saidas_consistentes(tmp_path):
    argv = _argv(tmp_path, "all")
    RO.main(argv)
    out = tmp_path / "runs" / "mock_opt"

    assert _ids_gerados(out) == sorted(TODOS)
    for algo in TODOS:
        data = json.loads((out / f"opt_{algo}_seed1.json").read_text())
        assert data["algorithm"] == algo
        assert data["seed"] == 1
        assert len(data["front_f"]) == len(data["front_genotypes"]) > 0

    summary = json.loads((out / "comparison_summary.json").read_text())
    assert [r["algorithm"] for r in summary] == TODOS
    assert [r["label"] for r in summary] == ROTULOS
    by_algo = {r["algorithm"]: r for r in summary}
    assert by_algo["sg-nsga2"]["n_total"] == by_algo["sg-moead"]["n_total"]
    assert by_algo["sg-nsga2"]["n_total"] < by_algo["nsga2"]["n_total"]
    assert by_algo["sg-moead"]["n_total"] < by_algo["moead"]["n_total"]


def test_cli_fronteiras_sg_confirmadas_por_avaliacao_real(tmp_path):
    argv = _argv(tmp_path, "sg")
    RO.main(argv)
    out = tmp_path / "runs" / "mock_opt"
    ev, _ = RO.build_evaluator(RO.parse(argv))

    for algo in ("sg-nsga2", "sg-moead"):
        data = json.loads((out / f"opt_{algo}_seed1.json").read_text())
        pop = [(np.asarray(g["y"]), np.asarray(g["n"])) for g in data["front_genotypes"]]
        for f_row, res in zip(data["front_f"], ev.evaluate_many(pop, workers=1, seed=ev.cfg.seed)):
            assert res.measured and res.feasible
            np.testing.assert_allclose(f_row, res.f)


@pytest.mark.parametrize(
    "algo,esperados",
    [
        ("exact", ["moead", "nsga2"]),
        ("sg", ["sg-moead", "sg-nsga2"]),
        ("sg-moead", ["sg-moead"]),
        ("nsga2", ["nsga2"]),
    ],
)
def test_cli_grupos_e_ids_individuais(tmp_path, algo, esperados):
    RO.main(_argv(tmp_path, algo))
    assert _ids_gerados(tmp_path / "runs" / "mock_opt") == esperados


def test_cli_opcoes_e_aliases_legados():
    args = RO.parse(["--sg-max-evals", "30", "--sg-beta", "0.8", "--sg-init-evals", "9", "--sg-evals-per-gen", "4",
                     "--sg-retrain-every", "3", "--n-neighbors", "7"])
    assert (args.sg_max_evals, args.sg_beta, args.sg_init_evals) == (30, 0.8, 9)
    assert (args.sg_evals_per_gen, args.sg_retrain_every, args.n_neighbors) == (4, 3, 7)
    assert args.algo == "exact"

    legado = RO.parse(["--saea-max-evals", "25", "--saea-beta", "0.2"])
    assert legado.sg_max_evals == 25 and legado.sg_beta == 0.2


@pytest.mark.parametrize("algo", ["saea", "both", "xyz"])
def test_cli_rejeita_algoritmos_fora_da_lista(algo):
    with pytest.raises(SystemExit):
        RO.parse(["--algo", algo])


def test_cli_orcamento_sg_configuravel(tmp_path):
    RO.main(_argv(tmp_path, "sg", "--sg-max-evals", "14", "--sg-init-evals", "8", "--sg-evals-per-gen", "3"))
    out = tmp_path / "runs" / "mock_opt"
    for algo in ("sg-nsga2", "sg-moead"):
        data = json.loads((out / f"opt_{algo}_seed1.json").read_text())
        assert data["n_evaluations"] <= 14
        assert data["gen_summary"][0]["n_eval"] == 8
