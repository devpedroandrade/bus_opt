"""Testes das métricas de fronteira (HV, IGD, Feasibility Rate, CV)."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import metrics as M


def test_nao_dominados():
    F = [[1, 3], [2, 2], [3, 1], [3, 3], [2, 2]]
    assert M.nondominated(F).tolist() == [True, True, True, False, True]      # duplicata não domina a si mesma


def test_hipervolume_conhecido():
    assert M.hypervolume_2d([[1, 3], [2, 2], [3, 1]], [4, 4]) == pytest.approx(6.0)
    assert M.hypervolume_2d([[1, 3], [2, 2], [3, 1], [3.5, 3.5]], [4, 4]) == pytest.approx(6.0)   # dominado não conta
    assert M.hypervolume_2d([[5, 1]], [4, 4]) == 0.0                                              # fora da referência
    assert M.hypervolume_2d([[1, 1]], [4, 4]) == pytest.approx(9.0)
    assert M.hypervolume_2d(np.zeros((0, 2)), [4, 4]) == 0.0


def test_hipervolume_cresce_ao_melhorar():
    a = M.hypervolume_2d([[2, 2]], [4, 4])
    b = M.hypervolume_2d([[2, 2], [1, 3]], [4, 4])
    c = M.hypervolume_2d([[1.5, 1.5]], [4, 4])
    assert b > a and c > a


def test_igd():
    R = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert M.igd(R, R) == 0.0
    assert M.igd([[0.0, 1.0]], R) == pytest.approx(np.sqrt(2) / 2)           # (0 + sqrt(2)) / 2
    assert M.igd(np.zeros((0, 2)), R) == float("inf")


def test_fronteira_de_referencia_e_normalizacao():
    ref = M.reference_front([[1, 3], [2, 2]], [[3, 1], [2.5, 2.5]])
    assert sorted(map(tuple, ref)) == [(1, 3), (2, 2), (3, 1)]
    assert np.allclose(M.normalize([[1, 3], [3, 1]], ideal=[1, 1], nadir=[3, 3]), [[0, 1], [1, 0]])


def test_run_metrics_ignora_nao_medidos_e_inviaveis():
    r = lambda f, feas, meas, cv=0.0: NS(f=f, feasible=feas, measured=meas, cv=cv)           # noqa: E731
    res = [r((1, 3), True, True), r((3, 1), True, True), r((0.1, 0.1), True, False),          # penalidade: fora
           r((0.2, 0.2), False, True, 0.5), r((2, 2), True, True)]
    m = M.run_metrics(res, ideal=[1, 1], nadir=[3, 3])
    assert m["n_front"] == 3 and m["n_total"] == 5 and m["n_feasible"] == 4
    assert m["feasibility_rate"] == pytest.approx(0.8) and m["mean_cv"] == pytest.approx(0.1)
    assert m["hv"] == pytest.approx(M.hypervolume_2d([[0, 1], [0.5, 0.5], [1, 0]], [1.1, 1.1]))
    assert m["igd"] is None
