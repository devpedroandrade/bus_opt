"""Testes dos algoritmos NSGA-II e MOEA/D via pymoo, do registro de algoritmos e dos componentes do MOEA/D."""
import dataclasses
import json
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

    rep_a = OPT.BusRepair(sp, seed=123)._do(problem, mut)
    rep_b = OPT.BusRepair(sp, seed=123)._do(problem, mut)
    np.testing.assert_array_equal(rep_a, rep_b)


@pytest.mark.parametrize("algo", ["nsga2", "moead"])
def test_execucao_nsga2_e_moead_ponta_a_ponta(calibrated_ev, tmp_path, algo):
    res = OPT.run_algorithm(calibrated_ev, algo=algo, pop_size=8, n_gen=3, seed=7, workers=1)
    assert res.algorithm == algo
    assert len(res.gen_summary) == (3 if algo == "nsga2" else 1 + 2 * 8)
    assert sum(g["n_eval"] for g in res.gen_summary) == len(res.all_results)
    assert len(res.all_results) >= 8
    assert res.front_f.ndim == 2 and res.front_f.shape[1] == 2
    assert len(res.front_f) == len(res.front_individuals)

    eval_front = calibrated_ev.evaluate_many(res.front_individuals, workers=1, seed=calibrated_ev.cfg.seed)
    for f_row, ind, ev_res in zip(res.front_f, res.front_individuals, eval_front):
        assert ev_res.feasible and ev_res.measured
        np.testing.assert_allclose(f_row, ev_res.f)

    out_json = tmp_path / f"{algo}.json"
    res.save_json(out_json)
    assert out_json.exists()
    saved = json.loads(out_json.read_text())
    assert len(saved["front_f"]) == len(saved["front_genotypes"])


@pytest.mark.parametrize("algo", ["nsga2", "moead"])
def test_reprodutibilidade_pymoo_com_mesma_semente(calibrated_ev, algo):
    r1 = OPT.run_algorithm(calibrated_ev, algo=algo, pop_size=6, n_gen=2, seed=99)
    r2 = OPT.run_algorithm(calibrated_ev, algo=algo, pop_size=6, n_gen=2, seed=99)

    np.testing.assert_allclose(r1.front_f, r2.front_f)
    assert len(r1.front_individuals) == len(r2.front_individuals)
    for ind1, ind2 in zip(r1.front_individuals, r2.front_individuals):
        np.testing.assert_array_equal(ind1.y, ind2.y)
        np.testing.assert_array_equal(ind1.n, ind2.n)

    assert len(r1.all_results) == len(r2.all_results)
    for a, b in zip(r1.all_results, r2.all_results):
        np.testing.assert_allclose(a.f, b.f)
        np.testing.assert_allclose(a.g_vector(), b.g_vector())
        assert a.feasible == b.feasible


def test_comparacao_metricas_entre_nsga2_e_moead(calibrated_ev):
    r_nsga = OPT.run_algorithm(calibrated_ev, algo="nsga2", pop_size=8, n_gen=3, seed=11)
    r_moead = OPT.run_algorithm(calibrated_ev, algo="moead", pop_size=8, n_gen=3, seed=11)

    ref_f = reference_front(r_nsga.front_f, r_moead.front_f)
    assert len(ref_f) >= 1
    ideal, nadir = ref_f.min(axis=0), ref_f.max(axis=0)
    m_nsga = run_metrics(r_nsga.all_results, ideal=ideal, nadir=nadir)
    m_moead = run_metrics(r_moead.all_results, ideal=ideal, nadir=nadir)
    assert m_nsga["hv"] >= 0.0 and m_moead["hv"] >= 0.0
    assert m_moead["feasibility_rate"] > 0.0


def test_registro_de_algoritmos_e_rotulos():
    assert OPT.ALGO_LABELS == {
        "nsga2": "NSGA-II",
        "moead": "MOEA/D",
        "sg-nsga2": "SG-NSGA-II",
        "sg-moead": "SG-MOEA/D",
    }
    assert OPT.expand_algos("exact") == ["nsga2", "moead"]
    assert OPT.expand_algos("sg") == ["sg-nsga2", "sg-moead"]
    assert OPT.expand_algos("all") == ["nsga2", "moead", "sg-nsga2", "sg-moead"]
    assert OPT.expand_algos("SG-MOEAD") == ["sg-moead"]
    assert OPT.algo_label("sg-nsga2") == "SG-NSGA-II"
    assert OPT.algo_label("xyz") == "XYZ"
    for legado in ("saea", "both"):
        with pytest.raises(ValueError, match="desconhecido"):
            OPT.expand_algos(legado)


def test_moead_replace_mask_regra_de_deb():
    fv_pop = np.array([2.0, 2.0, 2.0, 2.0])
    cv_pop = np.array([0.0, 0.0, 0.3, 0.3])
    fv_off = np.array([1.0, 3.0, 9.0, 9.0])

    viavel = OPT.moead_replace_mask(fv_off, 0.0, fv_pop, cv_pop)
    np.testing.assert_array_equal(viavel, [True, False, True, True])

    inviavel = OPT.moead_replace_mask(fv_off, 0.1, fv_pop, cv_pop)
    np.testing.assert_array_equal(inviavel, [False, False, True, True])

    inviavel_pior = OPT.moead_replace_mask(fv_off, 0.5, fv_pop, cv_pop)
    np.testing.assert_array_equal(inviavel_pior, [False, False, False, False])


def test_moead_componentes_pesos_vizinhanca_e_funcao_escalar(calibrated_ev):
    sp = SearchSpace.from_evaluator(calibrated_ev)
    weights, neighbors, decomposition = OPT.moead_components(calibrated_ev, sp, pop_size=8, n_neighbors=5)

    assert weights.shape == (8, 2)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)
    assert neighbors.shape == (8, 5)
    np.testing.assert_array_equal(neighbors[:, 0], np.arange(8))

    F = np.array([[5.0, 100.0], [6.0, 90.0], [7.0, 80.0]])
    fv = OPT.moead_scalarize(decomposition, F, weights[:3], ideal=np.array([4.0, 70.0]))
    assert fv.shape == (3,) and np.all(np.isfinite(fv))

    w_all, nb_all, _ = OPT.moead_components(calibrated_ev, sp, pop_size=4, n_neighbors=99)
    assert nb_all.shape == (4, 4) and len(w_all) == 4


def test_build_moead_usa_os_mesmos_pesos_do_componente_compartilhado(calibrated_ev):
    sp = SearchSpace.from_evaluator(calibrated_ev)
    algorithm = OPT.build_moead(sp, pop_size=8, n_neighbors=5, seed=1)
    np.testing.assert_allclose(algorithm.ref_dirs, OPT.moead_ref_dirs(8))
    assert algorithm.n_neighbors == 5


def test_fronteira_exclui_solucoes_viaveis_nao_medidas_no_simulador(calibrated_ev):
    sp = SearchSpace.from_evaluator(calibrated_ev)
    base = sp.baseline()
    real = calibrated_ev.evaluate(base.y, base.n)
    assert real.feasible and real.measured

    falso_dominante = dataclasses.replace(real, f=(0.001, 1.0), measured=False, feasible=True)
    inviavel_dominante = dataclasses.replace(real, f=(0.002, 2.0), measured=True, feasible=False)
    outro = sp.baseline()
    outro.n = np.maximum(outro.n - 1, np.maximum(sp.n_min, 1))
    problema = type("P", (), {})()
    problema.all_individuals = [base, outro, outro.copy()]
    problema.all_results = [real, falso_dominante, inviavel_dominante]

    front_f, front_inds = OPT._extract_aligned_front(problema)
    assert len(front_f) == len(front_inds) == 1
    np.testing.assert_allclose(front_f[0], real.f)



# ----------------------------------------------------------------------------------------------
# Protocolo de comparação (auditoria, item 5): término por orçamento de simulações reais
# ----------------------------------------------------------------------------------------------
def _alg_falso(ledger, n_gen):
    from types import SimpleNamespace

    return SimpleNamespace(problem=SimpleNamespace(ledger=ledger), n_gen=n_gen)


def _r(key, status="ok"):
    from types import SimpleNamespace

    return SimpleNamespace(key=key, status=status, metrics={"sim_runtime_s": 1.0})


def test_termination_por_orcamento_para_so_quando_gasta_as_simulacoes_reais():
    from protocol import SimLedger

    led = SimLedger()
    term = OPT.SimBudgetTermination(budget=5, max_gen=50, patience=3)
    led.register([_r("a"), _r("b")])
    term.update(_alg_falso(led, 1))
    assert term.perc < 1.0 and term.reason is None
    led.register([_r("a"), _r("b")])                       # repetidas: geração inteira sem custo, ainda não termina
    term.update(_alg_falso(led, 2))
    assert term.perc < 1.0 and term.reason is None
    led.register([_r("c"), _r("d"), _r("e")])
    term.update(_alg_falso(led, 3))
    assert term.perc >= 1.0 and term.reason == "budget"


def test_termination_guardas_contra_laco_sem_fim():
    from protocol import SimLedger

    led = SimLedger()
    led.register([_r("a")])
    term = OPT.SimBudgetTermination(budget=100, max_gen=50, patience=3)
    chamadas = 0
    while term.reason is None and chamadas < 20:           # nenhuma simulação nova: estagna após `patience` gerações
        chamadas += 1
        term.update(_alg_falso(led, chamadas))
    assert term.reason == "stagnation" and chamadas == 4

    led2 = SimLedger()
    t2 = OPT.SimBudgetTermination(budget=100, max_gen=4, patience=50)
    for g in range(1, 5):
        led2.register([_r(f"k{g}")])
        t2.update(_alg_falso(led2, g))
    assert t2.reason == "max_gen" and t2.perc >= 1.0


@pytest.mark.parametrize("algo", ["nsga2", "moead"])
def test_execucao_com_orcamento_em_simulacoes_reais(calibrated_ev, algo):
    res = OPT.run_algorithm(calibrated_ev, algo=algo, pop_size=8, n_gen=3, seed=7, budget=20, matsim_seed=999)
    assert res.budget == 20 and res.matsim_seed == 999 and {r.seed for r in res.all_results} == {999}
    assert res.stop_reason in ("budget", "max_gen", "stagnation")
    assert len(res.sim_cum) == len(res.all_results)
    distintas = {r.key for r in res.all_results if r.status != "static_infeasible"}
    assert res.n_sim == len(distintas) == res.sim_cum[-1]
    if res.stop_reason == "budget":
        assert res.n_sim >= 20

    dentro = res.results_at_budget()
    assert res.sim_cum[len(dentro) - 1] <= 20
    chaves_dentro = {r.key for r in dentro}
    assert len(res.front_individuals) >= 1
    for ind in res.front_individuals:                      # a fronteira só tem pontos gastos DENTRO do orçamento
        assert calibrated_ev.key(ind.y, ind.n, 999) in chaves_dentro
    d = res.to_dict()
    assert d["n_sim_at_budget"] <= 20 and d["n_evaluations"] == len(dentro) and len(d["eval_log"]) == len(res.all_results)


def test_execucao_sem_orcamento_mantem_o_comportamento_antigo(calibrated_ev):
    res = OPT.run_algorithm(calibrated_ev, algo="nsga2", pop_size=6, n_gen=2, seed=5)
    assert res.budget is None and res.stop_reason == "n_gen" and len(res.gen_summary) == 2
    assert len(res.results_at_budget()) == len(res.all_results)
    assert res.matsim_seed == calibrated_ev.cfg.seed


def test_stop_reason_le_o_termino_que_o_pymoo_realmente_usou():
    """O ``minimize`` pode copiar o objeto de término: ``reason`` só existe na cópia (res.algorithm.termination)."""
    from types import SimpleNamespace

    from protocol import SimLedger

    original = OPT.SimBudgetTermination(budget=5, max_gen=10)
    copia = OPT.SimBudgetTermination(budget=5, max_gen=10)
    copia.reason = "stagnation"
    res = SimpleNamespace(algorithm=SimpleNamespace(termination=copia))
    problem = SimpleNamespace(ledger=SimLedger())
    assert OPT._stop_reason(res, original, problem, 5) == "stagnation"
    assert OPT._stop_reason(SimpleNamespace(), original, problem, 5) == "unknown"      # nada preenchido e nada gasto
    original.reason = "budget"
    assert OPT._stop_reason(SimpleNamespace(), original, problem, 5) == "budget"
