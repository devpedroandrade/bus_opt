"""Testes do modelo substituto neural e dos otimizadores SG-NSGA-II e SG-MOEA/D (sem MATSim real)."""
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
    d = tmp_path_factory.mktemp("opt_sg")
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
        assert ind.validate(n_max=sp.n_max, r_min=sp.r_min, r_max=sp.r_max, n_min=sp.n_min, mask=sp.mask)


SG_ALGOS = ["sg-nsga2", "sg-moead"]
SG_KW = dict(pop_size=8, n_gen=4, max_evals=16, seed=21, epochs=100)


def test_config_orcamento_padrao_e_explicito():
    assert SUR.SGConfig(pop_size=20, n_gen=10).budget() == (100, 33, 7)
    assert SUR.SGConfig(pop_size=8, n_gen=4, max_evals=16).budget() == (16, 8, 2)
    cfg = SUR.SGConfig(pop_size=8, n_gen=4, max_evals=30, init_evals=10, evals_per_gen=5)
    assert cfg.budget() == (30, 10, 5)


def test_replacement_gain_segue_a_regra_de_deb():
    from optimizers import moead_replace_mask

    cases = [
        ([1.0, 1.5], 0.0, [2.0, 1.0], [0.0, 0.0], [0.5, 0.0]),            # ambos viáveis: ganho relativo
        ([5.0, 5.0], 0.0, [2.0, 1.0], [0.3, 0.0], [1.0, 0.0]),            # viável vence inviável: ganho 1
        ([1.0, 1.0], 0.1, [2.0, 2.0], [0.2, 0.05], [0.5, 0.0]),           # ambos inviáveis: menor CV
        ([0.1, 0.1], 0.1, [2.0, 2.0], [0.0, 0.0], [0.0, 0.0]),            # inviável nunca vence viável
    ]
    for fv_off, cv_off, fv_pop, cv_pop, expected in cases:
        gain = SUR.replacement_gain(fv_off, cv_off, fv_pop, cv_pop)
        np.testing.assert_allclose(gain, expected)
        mask = moead_replace_mask(np.asarray(fv_off), cv_off, np.asarray(fv_pop), np.asarray(cv_pop))
        np.testing.assert_array_equal(gain > 0.0, mask)


def test_avaliacao_de_candidatos_usa_z2_exato_e_substituto_para_z1(calibrated_ev):
    sp = SearchSpace.from_evaluator(calibrated_ev)
    cands = SUR.sample_around_baseline(sp, 6, np.random.default_rng(3))
    inds = [sp.baseline()] + cands
    X, Y = SUR.extract_training_data(
        inds, calibrated_ev.evaluate_many(inds, workers=1, seed=calibrated_ev.cfg.seed), calibrated_ev
    )
    sur = SUR.SurrogateEnsemble(n_models=3, epochs=60, seed=1).fit(X, Y)

    F_acq, CV_pred = SUR.evaluate_candidates_with_surrogate(cands, calibrated_ev, sur, beta=0.5)
    assert F_acq.shape == (6, 2) and CV_pred.shape == (6,)
    assert np.all(CV_pred >= 0.0) and np.all(F_acq[:, 0] >= 0.0)
    for ind, f in zip(cands, F_acq):
        assert f[1] == calibrated_ev.static(ind.y, ind.n)["z2_km"]

    order, F_rank, CV_rank = SUR.rank_candidates_with_surrogate(cands, calibrated_ev, sur, beta=0.5)
    np.testing.assert_allclose(F_rank, F_acq)
    np.testing.assert_allclose(CV_rank, CV_pred)
    assert sorted(order.tolist()) == list(range(6))
    empty = SUR.evaluate_candidates_with_surrogate([], calibrated_ev, sur)
    assert empty[0].shape == (0, 2) and empty[1].shape == (0,)


@pytest.mark.parametrize("algo", SG_ALGOS)
def test_sg_ponta_a_ponta_e_reprodutibilidade(calibrated_ev, tmp_path, algo):
    r1, sur1, val1 = SUR.run_sg_algorithm(calibrated_ev, algo, return_diagnostics=True, **SG_KW)
    r2 = SUR.run_sg_algorithm(calibrated_ev, algo, **SG_KW)

    assert r1.algorithm == algo
    assert sur1.is_fitted
    assert len(r1.all_results) <= SG_KW["max_evals"]
    assert len(r1.front_f) == len(r1.front_individuals) > 0
    assert "mean_spearman" in val1

    np.testing.assert_allclose(r1.front_f, r2.front_f)
    assert len(r1.all_results) == len(r2.all_results)
    for a, b in zip(r1.all_results, r2.all_results):
        np.testing.assert_allclose(a.f, b.f)
        assert a.feasible == b.feasible

    out_json = tmp_path / f"{algo}.json"
    r1.save_json(out_json)
    saved = json.loads(out_json.read_text())
    assert saved["algorithm"] == algo
    assert len(saved["front_f"]) == len(saved["front_genotypes"])


@pytest.mark.parametrize("algo", SG_ALGOS)
def test_sg_fronteira_so_tem_solucoes_viaveis_medidas_no_simulador(calibrated_ev, algo):
    res = SUR.run_sg_algorithm(calibrated_ev, algo, **SG_KW)

    measured_feasible = [r.f for r in res.all_results if r.feasible and r.measured]
    for f_row in res.front_f:
        assert any(np.allclose(f_row, f) for f in measured_feasible)

    eval_front = calibrated_ev.evaluate_many(res.front_individuals, workers=1, seed=calibrated_ev.cfg.seed)
    for f_row, ev_res in zip(res.front_f, eval_front):
        assert ev_res.feasible and ev_res.measured
        np.testing.assert_allclose(f_row, ev_res.f)


def test_sg_nsga2_e_sg_moead_compartilham_substituto_e_orcamento(calibrated_ev):
    r_n = SUR.run_sg_nsga2(calibrated_ev, **SG_KW)
    r_m = SUR.run_sg_moead(calibrated_ev, **SG_KW)

    assert len(r_n.all_results) == len(r_m.all_results) == SG_KW["max_evals"]
    assert r_n.gen_summary[0] == r_m.gen_summary[0]
    n_init = r_n.gen_summary[0]["n_eval"]
    for a, b in zip(r_n.all_results[:n_init], r_m.all_results[:n_init]):
        np.testing.assert_allclose(a.f, b.f)
    for gs_n, gs_m in zip(r_n.gen_summary[1:], r_m.gen_summary[1:]):
        assert gs_n["n_eval"] <= 2 and gs_m["n_eval"] <= 2
    assert sum(g["n_eval"] for g in r_n.gen_summary) == sum(g["n_eval"] for g in r_m.gen_summary)


@pytest.mark.parametrize("algo", SG_ALGOS)
def test_sg_nunca_reavalia_fenotipo_e_respeita_parametros_de_orcamento(calibrated_ev, algo):
    res = SUR.run_sg_algorithm(
        calibrated_ev, algo, pop_size=8, n_gen=5, seed=5, epochs=60, max_evals=24, init_evals=10, evals_per_gen=4,
        retrain_every=1, beta=1.0,
    )
    assert res.gen_summary[0]["n_eval"] == 10
    assert all(g["n_eval"] <= 4 for g in res.gen_summary[1:])
    assert len(res.all_results) <= 24
    keys = [r.key for r in res.all_results]
    assert len(keys) == len(set(keys))


def test_sg_moead_atribui_subproblemas_com_viaveis_primeiro(calibrated_ev):
    cfg = SUR.SGConfig(pop_size=6, n_gen=2, max_evals=14, epochs=40, n_models=2)
    run = SUR._SurrogateRun(calibrated_ev, cfg, seed=9, workers=1)
    run.initial_sampling()
    strat = SUR._SGMOEADStrategy(cfg)
    strat.start(run)

    n_sub = len(strat.weights)
    assert n_sub == 6 and len(strat.pop_inds) == n_sub
    assert strat.pop_F.shape == (n_sub, 2) and strat.pop_CV.shape == (n_sub,)
    assert strat.neighbors.shape[0] == n_sub
    n_feasible_init = sum(r.cv <= 0.0 for r in run.all_results)
    assert int(np.sum(strat.pop_CV <= 0.0)) == min(n_sub, n_feasible_init)
    feas_measured_f = np.asarray([r.f for r in run.all_results if r.measured and r.cv <= 0.0])
    np.testing.assert_allclose(strat.ideal, feas_measured_f.min(axis=0))


def _sg_moead_pronto(calibrated_ev):
    cfg = SUR.SGConfig(pop_size=6, n_gen=2, max_evals=30, epochs=40, n_models=2, evals_per_gen=4)
    run = SUR._SurrogateRun(calibrated_ev, cfg, seed=11, workers=1)
    run.initial_sampling()
    strat = SUR._SGMOEADStrategy(cfg)
    strat.start(run)
    return run, strat


def test_sg_moead_pool_e_selecao_respeitam_dominio_e_diversidade(calibrated_ev):
    run, strat = _sg_moead_pronto(calibrated_ev)
    n_sub = len(strat.weights)

    pool, owners = strat.make_pool(run)
    assert len(pool) == len(owners) > 0
    assert set(owners) <= set(range(n_sub))
    keys = [SUR._pheno_key(ind) for ind in pool]
    assert len(keys) == len(set(keys))
    assert not (set(keys) & run.evaluated_keys)
    for ind in pool:
        assert ind.validate(n_max=run.sp.n_max, r_min=run.sp.r_min, r_max=run.sp.r_max, n_min=run.sp.n_min, mask=run.sp.mask)

    k = min(4, len(pool))
    picked = strat.select(run, pool, owners, k)
    assert len(picked) == k and len(set(picked)) == k
    assert all(0 <= i < len(pool) for i in picked)
    if len(set(owners)) >= k:
        assert len({owners[i] for i in picked}) == k


def test_sg_moead_preseleciona_pelo_ganho_previsto_de_substituicao(calibrated_ev):
    run, strat = _sg_moead_pronto(calibrated_ev)
    pool, owners = strat.make_pool(run)
    assert len(pool) >= 6

    F_fake = np.tile(strat.ideal + 1e6, (len(pool), 1))
    CV_fake = np.zeros(len(pool))
    F_fake[3] = strat.ideal - 1.0
    F_fake[5] = strat.ideal - 1.0
    CV_fake[5] = 1.0

    original = SUR.evaluate_candidates_with_surrogate
    SUR.evaluate_candidates_with_surrogate = lambda cands, ev, sur, beta=0.5: (F_fake, CV_fake)
    try:
        picked = strat.select(run, pool, owners, 2)
    finally:
        SUR.evaluate_candidates_with_surrogate = original

    assert picked[0] == 3
    assert 5 not in picked[:1]


def test_sg_moead_update_usa_valores_reais_na_vizinhanca(calibrated_ev):
    from types import SimpleNamespace

    run, strat = _sg_moead_pronto(calibrated_ev)
    sub = 0
    N = strat.neighbors[sub]
    fora = np.setdiff1d(np.arange(len(strat.weights)), N)
    pop_F_antes = strat.pop_F.copy()
    child = run.sp.baseline()

    melhor = SimpleNamespace(f=tuple(strat.ideal - 1.0), cv=0.0, measured=True)
    strat.update(run, [child], [sub], [melhor])
    np.testing.assert_allclose(strat.ideal, melhor.f)
    np.testing.assert_allclose(strat.pop_F[N], np.tile(melhor.f, (len(N), 1)))
    np.testing.assert_array_equal(strat.pop_CV[N], 0.0)
    np.testing.assert_allclose(strat.pop_F[fora], pop_F_antes[fora])

    pop_F_meio = strat.pop_F.copy()
    pior = SimpleNamespace(f=tuple(strat.ideal + 1000.0), cv=0.7, measured=True)
    strat.update(run, [child], [sub], [pior])
    np.testing.assert_allclose(strat.pop_F, pop_F_meio)
    np.testing.assert_allclose(strat.ideal, melhor.f)

    nao_medido = SimpleNamespace(f=tuple(strat.ideal - 5.0), cv=1.0, measured=False)
    ideal_antes = strat.ideal.copy()
    strat.update(run, [child], [sub], [nao_medido])
    np.testing.assert_allclose(strat.ideal, ideal_antes)


@pytest.mark.parametrize("algo", SG_ALGOS)
def test_sg_fronteira_final_ignora_resultados_viaveis_sem_medicao(calibrated_ev, algo):
    import time

    run, _ = _sg_moead_pronto(calibrated_ev)
    inedito = next(
        ind for ind in SUR.sample_around_baseline(run.sp, 40, np.random.default_rng(99))
        if SUR._pheno_key(ind) not in run.evaluated_keys
    )
    intruso = dataclasses.replace(run.all_results[0], f=(0.001, 1.0), measured=False, feasible=True)
    run.all_inds.append(inedito)
    run.all_results.append(intruso)

    res = run.finish(algo, time.perf_counter(), False)
    assert res.algorithm == algo
    assert len(res.front_f) > 0
    for f_row in res.front_f:
        assert not np.allclose(f_row, intruso.f)
    measured_feasible = [r.f for r in run.all_results if r.feasible and r.measured]
    for f_row in res.front_f:
        assert any(np.allclose(f_row, f) for f in measured_feasible)


def test_run_sg_algorithm_rejeita_id_desconhecido(calibrated_ev):
    with pytest.raises(ValueError, match="desconhecido"):
        SUR.run_sg_algorithm(calibrated_ev, "saea", pop_size=4, n_gen=1)


def test_sg_alcanca_hv_competitivo_com_menos_avaliacoes(calibrated_ev):
    r_nsga = OPT.run_algorithm(calibrated_ev, algo="nsga2", pop_size=10, n_gen=4, seed=13)
    r_moead = OPT.run_algorithm(calibrated_ev, algo="moead", pop_size=10, n_gen=4, seed=13)
    sg_runs = {
        algo: SUR.run_sg_algorithm(calibrated_ev, algo, pop_size=10, n_gen=4, max_evals=20, seed=13, epochs=120)
        for algo in SG_ALGOS
    }

    ref_f = reference_front(r_nsga.front_f, r_moead.front_f, *[r.front_f for r in sg_runs.values()])
    ideal, nadir = ref_f.min(axis=0), ref_f.max(axis=0)
    for algo, res in sg_runs.items():
        assert len(res.all_results) < len(r_nsga.all_results)
        assert len(res.all_results) < len(r_moead.all_results)
        m = run_metrics(res.all_results, ideal=ideal, nadir=nadir)
        assert m["hv"] > 0.0, algo
        assert m["feasibility_rate"] > 0.0, algo


# ----------------------------------------------------------------------------------------------
# Protocolo de comparação (auditoria, item 5): orçamento em simulações reais e semente do MATSim
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("algo", ["sg-nsga2", "sg-moead"])
def test_sg_orcamento_e_simulacoes_reais_e_nao_depende_do_cache(calibrated_ev, algo):
    """A 2ª execução (mesma semente) acha tudo no cache: nenhuma simulação física, mesmo orçamento gasto."""
    kw = dict(pop_size=8, n_gen=6, seed=21, epochs=40, max_evals=20, init_evals=8, evals_per_gen=4,
              retrain_every=1, matsim_seed=777)
    a = SUR.run_sg_algorithm(calibrated_ev, algo, **kw)
    fisicas = len(calibrated_ev.runner.calls)
    b = SUR.run_sg_algorithm(calibrated_ev, algo, **kw)

    assert len(calibrated_ev.runner.calls) == fisicas                       # tudo veio do cache
    assert all(r.status == "cached" for r in b.all_results)
    assert a.n_sim == b.n_sim == 20 and a.stop_reason == b.stop_reason == "budget"
    assert a.budget == 20 and a.sim_cum[-1] == 20 and len(a.sim_cum) == len(a.all_results)
    assert a.sim_cost_s == pytest.approx(b.sim_cost_s)                      # custo ORIGINAL, não o do acerto de cache
    np.testing.assert_allclose(a.front_f, b.front_f)


def test_sg_inviavel_estatico_nao_gasta_orcamento(calibrated_ev):
    from individual import Individual

    cfg = SUR.SGConfig(pop_size=6, n_gen=2, max_evals=10, epochs=40, n_models=2)
    run = SUR._SurrogateRun(calibrated_ev, cfg, seed=1, workers=1)
    sp = SearchSpace.from_evaluator(calibrated_ev)
    sem_linhas = Individual(np.zeros(sp.L, dtype=int), sp.n0)               # viola R_min: nunca vai ao simulador
    res = run.evaluate([sem_linhas, sp.baseline()])
    assert res[0].status == "static_infeasible" and res[1].measured
    assert run.ledger.n_sim == 1 and run.remaining == 9


def test_sg_usa_a_semente_do_matsim_informada_e_a_registra(calibrated_ev):
    res = SUR.run_sg_nsga2(calibrated_ev, pop_size=6, n_gen=2, seed=3, epochs=40, max_evals=12, matsim_seed=4242)
    assert res.matsim_seed == 4242 and {r.seed for r in res.all_results} == {4242}
    padrao = SUR.run_sg_nsga2(calibrated_ev, pop_size=6, n_gen=2, seed=3, epochs=40, max_evals=12)
    assert padrao.matsim_seed == calibrated_ev.cfg.seed                      # sem matsim_seed: a do avaliador (antigo)


def test_sg_resultado_serializa_status_log_e_orcamento(calibrated_ev):
    res = SUR.run_sg_nsga2(calibrated_ev, pop_size=6, n_gen=3, seed=8, epochs=40, max_evals=14, matsim_seed=555)
    d = res.to_dict()
    assert d["budget"] == 14 and d["n_sim"] == d["n_sim_at_budget"] == 14 and d["matsim_seed"] == 555
    assert len(d["eval_log"]) == d["n_requests_total"] == len(res.all_results)
    assert [r["n_sim"] for r in d["eval_log"]] == sorted(r["n_sim"] for r in d["eval_log"])
    assert all(g["n_sim_cum"] <= 14 for g in d["gen_summary"]) and d["gen_summary"][-1]["n_sim_cum"] == 14
    assert d["status"]["counts"]["static_infeasible"] == 0 and 0.0 <= d["status"]["feasible_given_simulated"] <= 1.0
    json.dumps(d)                                                            # tudo serializável
