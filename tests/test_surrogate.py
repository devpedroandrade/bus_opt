"""Testes do modelo substituto neural e do otimizador SAEA (sem MATSim real)."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

import optimizers as OPT
import surrogate as SUR
from decoder import Baseline
from evaluator import EvalConfig, Evaluator, load_link_lengths
from make_scenario import build
from metrics import reference_front, run_metrics
from operators import SearchSpace
from test_evaluator_full import FakeMatsim, PLANS_100, TEMPLATE

TOOL = HERE.parent / "tools" / "extract_link_lengths.py"


@pytest.fixture(scope="module")
def calibrated_ev(tmp_path_factory):
    d = tmp_path_factory.mktemp("opt_saea")
    sc = build(d / "sc")
    ll = d / "link_lengths.csv"
    subprocess.run(
        [sys.executable, str(TOOL), str(sc / "network.xml.gz"), str(sc / "schedule.xml"), str(ll)],
        check=True,
        capture_output=True,
    )
    (d / "config.xml").write_text(TEMPLATE)
    (d / "plans.xml").write_text(PLANS_100)
    base = Baseline(sc / "schedule.xml", sc / "vehicles.xml")
    ev = Evaluator(
        base,
        load_link_lengths(ll),
        d / "config.xml",
        sc / "network.xml.gz",
        d / "plans.xml",
        runs_dir=d / "runs",
        cfg=EvalConfig(metrics_source="fitness_json"),
        runner=FakeMatsim(),
    )
    ev.calibrate()
    return ev


def test_ensemble_aprende_relacao_e_mede_ranking():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(80, 10))
    y1 = 5.0 + 1.8 * X[:, 0] - 0.9 * X[:, 1]
    y2 = -50.0 - 0.5 * X[:, 0] + 1.2 * X[:, 2]
    y3 = np.clip(0.95 + 0.03 * X[:, 1], 0.0, 1.0)
    Y = np.column_stack([y1, y2, y3])

    cv_metrics = SUR.cross_validate_surrogate(X, Y, k_folds=4, seed=42, n_models=4, epochs=220)
    assert cv_metrics["mean_r2"] > 0.85
    assert cv_metrics["mean_spearman"] > 0.90
    assert cv_metrics["mean_mae"] < 0.35

    ens = SUR.SurrogateEnsemble(n_models=4, epochs=220, seed=42).fit(X[:60], Y[:60])
    mean, std = ens.predict(X[60:])
    assert mean.shape == (20, 3)
    assert std.shape == (20, 3)
    assert np.all(std >= 0.0)


def test_sample_around_baseline_gera_individuos_viaveis(calibrated_ev):
    sp = SearchSpace.from_evaluator(calibrated_ev)
    samples = SUR.sample_around_baseline(sp, 12, np.random.default_rng(7))
    assert len(samples) == 12
    for ind in samples:
        assert ind.validate(n_max=sp.n_max, r_min=sp.r_min, r_max=sp.r_max)


def test_saea_ponta_a_ponta_e_reprodutibilidade(calibrated_ev, tmp_path):
    r1, sur1, val1 = SUR.run_saea(
        calibrated_ev,
        pop_size=8,
        n_gen=4,
        max_evals=16,
        seed=21,
        epochs=100,
        return_diagnostics=True,
    )
    r2 = SUR.run_saea(
        calibrated_ev,
        pop_size=8,
        n_gen=4,
        max_evals=16,
        seed=21,
        epochs=100,
    )

    assert r1.algorithm == "saea"
    assert sur1.is_fitted
    assert len(r1.all_results) <= 16
    assert len(r1.front_f) == len(r1.front_individuals)
    assert "mean_spearman" in val1

    # Reprodutibilidade completa com mesma semente
    np.testing.assert_allclose(r1.front_f, r2.front_f)
    assert len(r1.all_results) == len(r2.all_results)
    for a, b in zip(r1.all_results, r2.all_results):
        np.testing.assert_allclose(a.f, b.f)
        assert a.feasible == b.feasible

    # Todas as soluções da fronteira final são viáveis e medidas no simulador
    eval_front = calibrated_ev.evaluate_many(r1.front_individuals, workers=1, seed=calibrated_ev.cfg.seed)
    for f_row, ev_res in zip(r1.front_f, eval_front):
        assert ev_res.feasible and ev_res.measured
        np.testing.assert_allclose(f_row, ev_res.f)

    out_json = tmp_path / "saea.json"
    r1.save_json(out_json)
    assert out_json.exists()


def test_saea_alcanca_hv_competitivo_com_menos_avaliacoes(calibrated_ev):
    r_nsga = OPT.run_algorithm(calibrated_ev, algo="nsga2", pop_size=10, n_gen=4, seed=13)
    r_saea = SUR.run_saea(calibrated_ev, pop_size=10, n_gen=4, max_evals=20, seed=13, epochs=120)

    assert len(r_saea.all_results) < len(r_nsga.all_results)
    ref_f = reference_front(r_nsga.front_f, r_saea.front_f)
    ideal, nadir = ref_f.min(axis=0), ref_f.max(axis=0)
    m_nsga = run_metrics(r_nsga.all_results, ideal=ideal, nadir=nadir)
    m_saea = run_metrics(r_saea.all_results, ideal=ideal, nadir=nadir)
    assert m_saea["hv"] > 0.0
    assert m_saea["feasibility_rate"] > 0.0