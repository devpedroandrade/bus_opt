"""Testes dos algoritmos NSGA-II e MOEA/D via pymoo (sem MATSim real)."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

import optimizers as OPT
from decoder import Baseline
from evaluator import EvalConfig, Evaluator, load_link_lengths
from individual import Individual
from make_scenario import build
from metrics import reference_front, run_metrics
from operators import SearchSpace
from test_evaluator_full import FakeMatsim, PLANS_100, TEMPLATE

TOOL = HERE.parent / "tools" / "extract_link_lengths.py"


@pytest.fixture(scope="module")
def calibrated_ev(tmp_path_factory):
    d = tmp_path_factory.mktemp("opt_pymoo")
    sc = build(d / "sc")
    ll = d / "link_lengths.csv"
    subprocess.run([sys.executable, str(TOOL), str(sc / "network.xml.gz"), str(sc / "schedule.xml"), str(ll)],
                   check=True, capture_output=True)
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


def test_operadores_pymoo_respeitam_dimensoes_e_viabilidade(calibrated_ev):
    sp = SearchSpace.from_evaluator(calibrated_ev)
    problem = OPT.BusOptProblem(calibrated_ev, sp=sp)

    X0 = OPT.BusSampling(sp)._do(problem, 10, random_state=np.random.default_rng(1))
    assert X0.shape == (10, problem.n_var)

    parents = np.stack([X0[:5], X0[5:]], axis=0)
    off = OPT.BusCrossover(sp, prob=1.0)._do(problem, parents, random_state=np.random.default_rng(2))
    assert off.shape == (2, 5, problem.n_var)

    mut = OPT.BusMutation(sp, pm=1.0)._do(problem, X0, random_state=np.random.default_rng(3))
    rep = OPT.BusRepair(sp)._do(problem, mut, random_state=np.random.default_rng(4))
    for row in rep:
        ind = Individual.from_vector(row, sp.L, sp.H)
        assert ind.validate(n_max=sp.n_max, r_min=sp.r_min, r_max=sp.r_max)


@pytest.mark.parametrize("algo", ["nsga2", "moead"])
def test_execucao_nsga2_e_moead_ponta_a_ponta(calibrated_ev, tmp_path, algo):
    res = OPT.run_algorithm(calibrated_ev, algo=algo, pop_size=8, n_gen=3, seed=7, workers=1)
    assert res.algorithm == algo
    assert len(res.gen_summary) == 3
    assert len(res.all_results) >= 8
    assert res.front_f.ndim == 2 and res.front_f.shape[1] == 2

    out_json = tmp_path / f"{algo}.json"
    res.save_json(out_json)
    assert out_json.exists()


def test_reprodutibilidade_pymoo_com_mesma_semente(calibrated_ev):
    r1 = OPT.run_algorithm(calibrated_ev, algo="nsga2", pop_size=6, n_gen=2, seed=99)
    r2 = OPT.run_algorithm(calibrated_ev, algo="nsga2", pop_size=6, n_gen=2, seed=99)
    assert np.allclose(r1.front_f, r2.front_f)


def test_comparacao_metricas_entre_nsga2_e_moead(calibrated_ev):
    r_nsga = OPT.run_algorithm(calibrated_ev, algo="nsga2", pop_size=8, n_gen=3, seed=11)
    r_moead = OPT.run_algorithm(calibrated_ev, algo="moead", pop_size=8, n_gen=3, seed=11)

    ref_f = reference_front(r_nsga.front_f, r_moead.front_f)
    assert len(ref_f) >= 1
    ideal, nadir = ref_f.min(axis=0), ref_f.max(axis=0)
    m_nsga = run_metrics(r_nsga.all_results, ideal=ideal, nadir=nadir)
    m_moead = run_metrics(r_moead.all_results, ideal=ideal, nadir=nadir)
    assert m_nsga["hv"] >= 0.0 and m_moead["hv"] >= 0.0