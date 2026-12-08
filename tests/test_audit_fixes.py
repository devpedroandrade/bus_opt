"""Testes de regressão para todos os achados da auditoria técnica (Passos 1 a 6)."""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from lxml import etree

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]

import metrics as M
import operators as OP
import optimizers as OPT
import p1_analysis as P1
import protocol as PROTO
import stats as ST
import surrogate as SUR
from decoder import PARSER, Baseline, plan
from evaluator import EvalConfig, Evaluator, events_metrics, itinerary_headways, load_link_lengths, read_sim_metrics
from individual import Individual

SC = ROOT / "scenario"


# ------------------------------------------------------------------ Passo 1: scenario/config.xml
def test_config_matsim_tem_memoria_inovacao_waitingpt_e_stm():
    tree = etree.parse(str(SC / "config.xml"), PARSER)
    val = lambda m, p: tree.find(f"./module[@name='{m}']/param[@name='{p}']").get("value")  # noqa: E731
    assert int(val("replanning", "maxAgentPlanMemorySize")) >= 5
    assert 0.0 < float(val("replanning", "fractionOfIterationsToDisableInnovation")) < 1.0
    assert val("STM", "stmInfoDir") == "STM_INFO"
    wpt = tree.find("./module[@name='scoring']/parameterset[@type='scoringParameters']/param[@name='waitingPt']")
    assert wpt is not None and float(wpt.get("value")) < 0.0


# ------------------------------------------------------------------ Passo 2: MOEA/D normalizado
def test_moead_scalarize_invariante_a_escala_de_z1_vs_z2():
    """Com normalização (ideal, nadir), peso [0.9, 0.1] prefere Z1 baixo mesmo quando Z2 é 1000x maior."""
    from pymoo.decomposition.tchebicheff import Tchebicheff

    decomp = Tchebicheff()
    ideal = np.array([4.0, 7000.0])
    nadir = np.array([15.0, 10000.0])
    w = np.array([[0.9, 0.1]])

    f_low_z1 = np.array([[4.0, 10000.0]])      # melhor espera
    f_high_z1 = np.array([[15.0, 9990.0]])     # espera quase 4x pior, Z2 só 0.1% menor

    v_low = float(OPT.moead_scalarize(decomp, f_low_z1, w, ideal, nadir)[0])
    v_high = float(OPT.moead_scalarize(decomp, f_high_z1, w, ideal, nadir)[0])
    assert v_low < v_high


# ------------------------------------------------------------------ Passo 3: Headway de itinerário, mutação e features
def test_itinerary_headways_detecta_buraco_no_corredor_e_reparo_corrige():
    base = Baseline(SC / "schedule.xml", SC / "vehicles.xml")
    lengths = load_link_lengths(SC / "link_lengths.csv")
    ev = Evaluator(
        base, lengths, SC / "config.xml", SC / "network.xml.gz", SC / "plans.xml",
        runs_dir=SC.parent / ".tmp_unused_audit_test", cfg=EvalConfig(metrics_source="fitness_json"),
        runner=lambda *a: None,
    )
    try:
        sp = OP.SearchSpace.from_evaluator(ev)
        assert base.K == 13 and base.R == 1463

        # Desativa um bloco contíguo de partidas no meio de um itinerário movimentado -> viola headway do corredor
        M_bad = base.encode_baseline_matrix()
        kh, entries = max(sp.itin_band_routes.items(), key=lambda kv: len(kv[1]))
        mid = len(entries) // 2
        for _t, r in entries[mid - 3 : mid + 4]:
            M_bad[r, 0] = 0
        st_bad = ev.static(M_bad)
        assert ev.static_constraints(st_bad)["headway"] > 0.0

        # O reparo reativa rotas intermediárias e restaura a viabilidade de headway
        M_rep = OP.repair_matrix(sp, M_bad, np.random.default_rng(1))
        st_rep = ev.static(M_rep)
        assert ev.static_constraints(st_rep)["headway"] <= 1e-9

        # Mutação em R=1463 escala (aplica múltiplos passos em vez de apenas 1 gene em 5852)
        ind0 = sp.baseline()
        ind_m, op = OP.mutate(sp, ind0, np.random.default_rng(2), pm=1.0)
        assert op is not None
        assert int(np.count_nonzero(ind_m.matrix != ind0.matrix)) > 1

        # Featurize projeta para K*(1+H) = 52 dimensões em vez de 5852
        feat = SUR.featurize(ind0.y, ind0.n, mask=base.mask, base=base)
        assert feat.shape == (base.K * (1 + base.H),) == (52,)
    finally:
        import shutil
        shutil.rmtree(SC.parent / ".tmp_unused_audit_test", ignore_errors=True)


# ------------------------------------------------------------------ Passo 4: Z1 unserved, surrogate CV, workers
def test_events_metrics_conta_unserved_sem_sobrescrever_e_aplica_penalidade(tmp_path):
    xml = """<events version="1.0">
    <event time="100.0" type="waitingForPt" agent="p0" atStop="s1"/>
    <event time="160.0" type="PersonEntersVehicle" person="p0" vehicle="b1"/>
    <event time="200.0" type="waitingForPt" agent="p1" atStop="s1"/>
    <event time="500.0" type="waitingForPt" agent="p1" atStop="s2"/>
    </events>"""
    with gzip.open(tmp_path / "output_events.xml.gz", "wt") as f:
        f.write(xml)
    (tmp_path / "scorestats.csv").write_text("iteration;avg_executed\n0;-10.0\n")

    em = events_metrics(tmp_path)
    # p1 teve 2 waitingForPt sem embarque -> ambos contabilizados (sem sobrescrever o 1º em silêncio)
    assert em["boardings"] == 1 and em["pt_users"] == 1 and em["unserved"] == 2
    m_plain = read_sim_metrics(tmp_path, 2)
    m_pen = read_sim_metrics(tmp_path, 2, unserved_wait_penalty_s=600.0)
    assert m_plain["avg_wait"] == pytest.approx(1.0)
    assert m_pen["avg_wait"] == pytest.approx((60.0 + 2 * 600.0) / 3 / 60.0)


def test_sg_config_budget_limita_init_evals_ao_total():
    cfg = SUR.SGConfig(pop_size=10, n_gen=5, max_evals=12, init_evals=30)
    total, n_init, _ = cfg.budget()
    assert total == 12 and n_init == 12


def test_load_dataset_jsonl_usa_ref_pt_users_e_grupos_sem_leakage(tmp_path):
    p = tmp_path / "dataset.jsonl"
    rows = []
    for seed in (1, 2, 3):
        for k, y in (("a", [1, 1]), ("b", [1, 0]), ("c", [0, 1])):
            rows.append(json.dumps({
                "key": f"{k}_{seed}", "seed": seed, "y": y, "n_eff": [[2, 1], [1, 1]],
                "z2_km": 100.0, "sim": {"avg_wait": 5.0, "avg_score": -10.0, "n_agents": 100, "pt_users": 50},
            }))
    p.write_text("\n".join(rows))
    X, Y, groups = SUR.load_dataset_jsonl(p, ref_pt_users=50, return_groups=True)
    assert X.shape[0] == 9 and len(set(groups)) == 3
    assert np.allclose(Y[:, 2], 1.0)       # 50 / ref_pt_users(50) == 1.0 (e não 50/100 == 0.5)
    cv = SUR.cross_validate_surrogate(X, Y, k_folds=3, groups=groups, n_models=2, epochs=20)
    assert "mean_mae" in cv


# ------------------------------------------------------------------ Passo 5: stats, p1_analysis, metrics, sim_cost_s
def test_stats_pareado_usa_probabilidade_pareada_e_n_nonzero():
    # Forte efeito de semente (CRN): A vence B em 100% das sementes por +0.5, embora distribuições se sobreponham
    a = {s: float(s * 10 + 0.5) for s in range(12)}
    b = {s: float(s * 10) for s in range(12)}
    row = ST.compare_algorithms({"a": a, "b": b}, higher_is_better=True, paired=True)[0]
    assert row["a12"] == pytest.approx(1.0) and row["efeito"] == "grande" and row["melhor"] == "a"
    # Com empates (diferenças nulas), min_p reflete apenas diferenças não-nulas
    a_tie = {**a, 0: 0.0, 1: 10.0}
    row_tie = ST.compare_algorithms({"a": a_tie, "b": b}, higher_is_better=True, paired=True)[0]
    assert row_tie["min_p"] == pytest.approx(2.0 / 2**10)


def test_p1_z1_mde_com_df_usa_quantil_t():
    mde_norm = P1.z1_mde(1.0, r=3)
    mde_t = P1.z1_mde(1.0, r=3, df=4)
    assert mde_t > mde_norm


def test_reference_front_aceita_entradas_vazias():
    empty = M.reference_front([], np.zeros((0, 2)))
    assert empty.shape == (0, 2)


def test_evaluator_nao_cria_config_em_scenario_por_padrao():
    assert EvalConfig().config_beside_template is False
