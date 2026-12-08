"""Testes de tools/validate_fronts.py em modo --mock (sem MATSim/Java)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]

import run_optimization as RO  # noqa: E402
import validate_fronts as VF  # noqa: E402
from protocol import ReferenceSpec, matsim_seed_for_run  # noqa: E402


def _rodar_busca(tmp_path):
    RO.main(["--mock", "--scenario", str(ROOT / "scenario"), "--runs", str(tmp_path / "runs"), "--algo", "sg-nsga2",
             "--pop-size", "6", "--n-gen", "3", "--seeds", "1"])
    return tmp_path / "runs" / "mock_opt"


def test_validate_fronts_grava_val_json_com_sementes_independentes(tmp_path):
    out = _rodar_busca(tmp_path)
    VF.main(["--mock", "--scenario", str(ROOT / "scenario"), "--runs", str(tmp_path / "runs"), "--n-seeds", "3"])

    opt = json.loads((out / "opt_sg-nsga2_seed1.json").read_text())
    val = json.loads((out / "val_sg-nsga2_seed1.json").read_text())
    assert val["algorithm"] == "sg-nsga2" and val["seed"] == 1
    # sementes de validação: 3 (a mesma quantidade da baseline medida nelas), distintas da busca e da baseline original
    assert len(val["validation_seeds"]) == 3 and val["reference"]["seeds"] == val["validation_seeds"]
    assert not set(val["validation_seeds"]) & {opt["matsim_seed"], 4711}
    assert val["n_front_in"] == len(opt["front_f"]) == val["n_revalidated"]
    assert all(len(p["z1_per_seed"]) == 3 for p in val["points"])
    assert 0 < val["n_still_feasible"] <= val["n_revalidated"]
    assert len(val["front_f_validated"]) == len(val["front_genotypes_validated"]) > 0
    f = np.asarray(val["front_f_validated"])
    assert np.all(np.diff(f[:, 0]) >= 0)                                      # ordenada por Z1
    # o Z2 é exato: o revalidado coincide com o da busca; o mock é determinístico, então o Z1 também
    for p in val["points"]:
        assert p["f_val"][1] == pytest.approx(p["f_search"][1])
        assert p["f_val"][0] == pytest.approx(p["f_search"][0])
    assert val["z1_optimism_mean"] == pytest.approx(0.0, abs=1e-9)
    assert val["hv_validated"] == pytest.approx(val["hv_search"])             # havia reference.json na pasta


def test_validate_fronts_max_points_limita_e_mantem_as_pontas(tmp_path):
    out = _rodar_busca(tmp_path)
    VF.main(["--mock", "--scenario", str(ROOT / "scenario"), "--runs", str(tmp_path / "runs"), "--n-seeds", "3",
             "--max-points", "3"])
    val = json.loads((out / "val_sg-nsga2_seed1.json").read_text())
    opt = json.loads((out / "opt_sg-nsga2_seed1.json").read_text())
    assert val["n_revalidated"] == 3 < val["n_front_in"]
    assert val["points"][0]["f_search"] == opt["front_f"][0] and val["points"][-1]["f_search"] == opt["front_f"][-1]


def test_spread_inclui_as_pontas():
    assert VF._spread(5, None) == [0, 1, 2, 3, 4] and VF._spread(5, 9) == [0, 1, 2, 3, 4]
    assert VF._spread(10, 3) == [0, 4, 10 - 1] or VF._spread(10, 3)[0] == 0 and VF._spread(10, 3)[-1] == 9
    assert len(VF._spread(100, 4)) == 4
