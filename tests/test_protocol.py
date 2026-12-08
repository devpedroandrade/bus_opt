"""Testes do protocolo de comparação (src/protocol.py): contabilidade de simulações reais, sementes do
MATSim, referência fixa, curvas de HV e revalidação. Não dependem de pymoo nem do MATSim."""
import itertools
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

import metrics as M
import protocol as P
from decoder import Baseline
from evaluator import EvalConfig, Evaluator, load_link_lengths
from individual import Individual
from make_scenario import build
from operators import SearchSpace, init_population
from test_evaluator_full import FakeMatsim, PLANS_100, TEMPLATE

TOOL = HERE.parent / "tools" / "extract_link_lengths.py"


class SlowFake(FakeMatsim):
    """FakeMatsim com custo mensurável por simulação (o runtime original é gravado no result.json)."""

    def __call__(self, config_path, run_dir):
        time.sleep(0.02)
        return super().__call__(config_path, run_dir)


def _make_ev(d, runner):
    sc = build(d / "sc")
    ll = d / "link_lengths.csv"
    subprocess.run([sys.executable, str(TOOL), str(sc / "network.xml.gz"), str(sc / "schedule.xml"), str(ll)],
                   check=True, capture_output=True)
    (d / "config.xml").write_text(TEMPLATE)
    (d / "plans.xml").write_text(PLANS_100)
    base = Baseline(sc / "schedule.xml", sc / "vehicles.xml")
    ev = Evaluator(base, load_link_lengths(ll), d / "config.xml", sc / "network.xml.gz", d / "plans.xml",
                   runs_dir=d / "runs", cfg=EvalConfig(metrics_source="fitness_json"), runner=runner)
    ev.calibrate()
    return ev


@pytest.fixture(scope="module")
def ev(tmp_path_factory):
    return _make_ev(tmp_path_factory.mktemp("proto"), SlowFake())


def _res(key, status="ok", f=(1.0, 2.0), feasible=True, measured=True, cv=0.0, cost=0.5):
    return NS(key=key, status=status, f=f, feasible=feasible, measured=measured, cv=cv,
              metrics={"sim_runtime_s": cost})


# ------------------------------------------------------------------------------------ sementes
def test_semente_do_matsim_varia_com_a_semente_evolutiva_e_e_comum_aos_algoritmos():
    a1, a2 = P.matsim_seed_for_run(1), P.matsim_seed_for_run(2)
    assert a1 != a2
    assert P.matsim_seed_for_run(1) == a1                      # determinística: mesma semente -> mesmo valor
    assert 0 <= a1 < 2**31                                      # cabe no randomSeed do MATSim
    # a função não recebe o algoritmo: NSGA-II, MOEA/D, SG-* veem a MESMA semente do MATSim na semente s
    assert len({P.matsim_seed_for_run(7) for _algo in ("nsga2", "moead", "sg-nsga2", "sg-moead")}) == 1


def test_semente_do_matsim_evita_sementes_proibidas_e_modo_fixo():
    s = P.matsim_seed_for_run(1)
    outra = P.matsim_seed_for_run(1, avoid=[s])
    assert outra != s and outra == P.matsim_seed_for_run(1, avoid=[s])
    assert P.matsim_seed_for_run(1, mode="fixed", fixed=4711) == 4711
    assert P.matsim_seed_for_run(99, mode="fixed", fixed=4711) == 4711        # comportamento antigo
    with pytest.raises(ValueError, match="desconhecido"):
        P.matsim_seed_for_run(1, mode="xyz")


def test_sementes_de_validacao_sao_distintas_das_da_busca_e_da_baseline():
    busca = [P.matsim_seed_for_run(s) for s in range(1, 30)]
    v = P.validation_seeds(10, avoid=busca + [4711])
    assert len(v) == len(set(v)) == 10
    assert not set(v) & set(busca) and 4711 not in v
    assert P.validation_seeds(10, avoid=busca + [4711]) == v                  # as mesmas para todas as fronteiras


# --------------------------------------------------------------------------- livro-caixa lógico
def test_ledger_conta_so_a_primeira_requisicao_de_cada_chave():
    led = P.SimLedger()
    cum = led.register([_res("a"), _res("b"), _res("a", status="cached"), _res("c")])
    assert cum == [1, 2, 2, 3] and led.n_sim == 3
    assert led.register([_res("b"), _res("d")]) == [3, 4]                     # repetida entre chamadas: de graça
    assert "a" in led and "z" not in led
    assert led.cost_s == pytest.approx(4 * 0.5)


def test_ledger_inviavel_estatico_nao_gasta_simulacao_mas_falha_gasta():
    led = P.SimLedger()
    cum = led.register([_res("a"), _res("s", status="static_infeasible", cost=0.0),
                        _res("f", status="failed", measured=False, feasible=False, cost=0.0), _res("b")])
    assert cum == [1, 1, 2, 3]


def test_acerto_de_cache_de_outra_execucao_conta_como_simulacao_e_custo_nao_depende_da_ordem(ev):
    """O viés central: quem roda depois herda o cache. A contagem e o custo de uma execução não podem mudar."""
    sp = SearchSpace.from_evaluator(ev)
    pop = init_population(sp, 6, np.random.default_rng(3))
    seed = 123456
    primeira, segunda = P.SimLedger(), P.SimLedger()

    r1 = ev.evaluate_many(pop, seed=seed)                    # roda de verdade e enche o cache em disco
    primeira.register(r1)
    r2 = ev.evaluate_many(pop, seed=seed)                    # a "outra execução": tudo vem do cache
    segunda.register(r2)

    assert any(r.status == "ok" for r in r1) and all(r.status == "cached" for r in r2)
    assert primeira.n_sim == segunda.n_sim == len({r.key for r in r1 if r.status != "static_infeasible"})
    assert primeira.cost_s == pytest.approx(segunda.cost_s) and primeira.cost_s > 0     # custo ORIGINAL, não o do acerto
    assert sum(r.runtime_s for r in r2) < primeira.cost_s                                # o tempo de parede, sim, caiu


def test_semente_do_matsim_diferente_gera_chaves_e_simulacoes_diferentes(ev):
    ind = SearchSpace.from_evaluator(ev).baseline()
    antes = len(ev.runner.calls)
    a = ev.evaluate(ind.y, ind.n, seed=11)
    b = ev.evaluate(ind.y, ind.n, seed=12)
    assert a.key != b.key
    assert len(ev.runner.calls) - antes == 2
    led = P.SimLedger()
    assert led.register([a, b]) == [1, 2]


def test_prefix_at_budget():
    cum = [1, 2, 2, 3, 3, 4, 5, 5]
    assert P.prefix_at_budget(cum, 3) == 5          # os repetidos logo após a 3ª simulação cabem; a 4ª não
    assert P.prefix_at_budget(cum, 4) == 6
    assert P.prefix_at_budget(cum, 100) == len(cum)
    assert P.prefix_at_budget(cum, 0) == 0
    assert P.prefix_at_budget(cum, None) == len(cum)
    assert P.prefix_at_budget([], 5) == 0


# ------------------------------------------------------------------------------------ status
def test_classify_e_contagens_separam_causas_de_inviabilidade():
    rs = [_res("a"), _res("b", feasible=False, cv=0.2), _res("c", measured=False, f=(9, 9), feasible=True),
          _res("d", status="static_infeasible", feasible=False, measured=False),
          _res("e", status="failed", feasible=False, measured=False)]
    assert [P.classify(r) for r in rs] == ["feasible", "sim_infeasible", "unmeasured", "static_infeasible", "failed"]
    sc = P.status_counts(rs)
    assert sc["counts"] == {"feasible": 1, "sim_infeasible": 1, "unmeasured": 1, "static_infeasible": 1, "failed": 1}
    assert sc["rates"]["failed"] == pytest.approx(0.2)
    assert sc["feasible_given_simulated"] == pytest.approx(1 / 4)       # só as 4 que foram ao simulador
    assert P.status_counts([])["feasible_given_simulated"] == 0.0


def test_eval_log_alinha_resultados_e_acumulado():
    rs = [_res("a", f=(1.5, 2.5)), _res("a", status="cached", f=(1.5, 2.5)), _res("b", feasible=False, cv=0.3)]
    log = P.eval_log(rs, [1, 1, 2])
    assert [r["n_sim"] for r in log] == [1, 1, 2]
    assert log[0]["f"] == [1.5, 2.5] and log[2]["cls"] == "sim_infeasible" and log[2]["cv"] == 0.3
    assert [r["i"] for r in log] == [0, 1, 2]


# ------------------------------------------------------------------- fronteira e curva de HV
def _log(points):
    """points: (n_sim, f, feasible, measured)."""
    return [dict(i=i, key=str(i), status="ok", cls="feasible" if fe else "sim_infeasible", n_sim=n, f=list(f),
                 cv=0.0 if fe else 1.0, feasible=fe, measured=me) for i, (n, f, fe, me) in enumerate(points)]


def test_front_at_budget_recorta_pelo_numero_de_simulacoes_e_ignora_inviaveis():
    log = _log([(1, (3, 3), True, True), (2, (1, 5), True, True), (3, (0.5, 0.5), False, True),
                (4, (0.6, 0.6), True, False), (5, (2, 2), True, True)])
    np.testing.assert_allclose(P.front_at_budget(log, 2), [[1, 5], [3, 3]])
    np.testing.assert_allclose(P.front_at_budget(log, 5), [[1, 5], [2, 2]])
    assert P.front_at_budget(log, 0).shape == (0, 2)
    assert P.front_at_budget([], 3).shape == (0, 2)


def test_curva_de_hv_confere_com_o_calculo_direto_e_nao_decresce():
    spec = P.ReferenceSpec(ideal=(0.0, 0.0), nadir=(10.0, 10.0))
    rng = np.random.default_rng(0)
    pts = [(i + 1, tuple(rng.uniform(1, 9, 2)), True, True) for i in range(40)]
    log = _log(pts)
    cps = [1, 5, 10, 20, 40]
    curve = P.hv_curve(log, spec, cps)
    assert np.all(np.diff(curve) >= -1e-12)
    for c, v in zip(cps, curve):
        assert v == pytest.approx(spec.hv(P.front_at_budget(log, c)))
    assert P.hv_curve([], spec, cps).tolist() == [0.0] * 5


# ------------------------------------------------------------------------------ referência fixa
def test_hv_com_referencia_fixa_nao_depende_de_quem_esta_no_conjunto():
    """Antes: ideal/nadir saíam da união das fronteiras comparadas, então o HV de A mudava com B."""
    A = np.array([[2.0, 8.0], [4.0, 5.0], [6.0, 3.0]])
    B = np.array([[1.0, 9.0], [3.0, 4.0], [8.0, 1.0]])
    spec = P.ReferenceSpec(ideal=(0.0, 0.0), nadir=(10.0, 10.0))
    hv_a = spec.hv(A)

    def hv_movel(F, *outros):
        ref = M.reference_front(F, *outros)
        return M.hypervolume_2d(M.pareto_front(M.normalize(F, ref.min(axis=0), ref.max(axis=0))), (1.1, 1.1))

    assert spec.hv(A) == hv_a                                              # nada no conjunto o altera
    assert hv_movel(A) != pytest.approx(hv_movel(A, B))                    # a referência móvel muda o HV de A
    assert hv_movel(A) != pytest.approx(hv_a)


def test_referencia_roundtrip_igd_e_congelamento(tmp_path):
    spec = P.ReferenceSpec(ideal=(1.0, 100.0), nadir=(5.0, 900.0), tag="t")
    assert spec.igd([[2.0, 300.0]]) is None                                # sem fronteira congelada o IGD é indefinido
    F1 = np.array([[2.0, 500.0], [3.0, 300.0]])
    F2 = np.array([[1.5, 600.0], [4.0, 250.0], [3.5, 600.0]])
    frozen = P.freeze_reference_front(spec, {"nsga2:1": F1, "moead:1": F2})
    ref_front = np.asarray(frozen.ref_front)
    assert len(ref_front) == 4 and np.all(np.diff(ref_front[:, 0]) > 0)    # não-dominados da união (3.5, 600 sai)
    assert frozen.ref_front_runs == ["moead:1", "nsga2:1"]
    assert spec.ref_front is None                                          # a original não foi mexida
    assert frozen.igd(ref_front) == pytest.approx(0.0)
    assert frozen.igd(np.zeros((0, 2))) == float("inf")

    f = tmp_path / "ref.json"
    frozen.save(f)
    back = P.ReferenceSpec.load(f)
    assert back == frozen
    with pytest.raises(ValueError):
        P.freeze_reference_front(spec, {})


def test_limites_analiticos_de_z2_sao_exatos(ev):
    z2_lo, z2_hi = P.z2_bounds(ev)
    base, R = ev.base, ev.base.R
    n_hi = np.where(base.mask, base.n_max[:, None], 0)
    assert z2_hi == pytest.approx(ev.static(np.ones(R, int), n_hi)["z2_km"])
    # força bruta: o menor Z2 entre TODOS os conjuntos de rotas viáveis (n = n_min) coincide com z2_lo
    n_lo = np.where(base.mask, np.maximum(ev.n_min, 1), 0)
    melhor = min(ev.static(np.array(y), n_lo)["z2_km"] for y in itertools.product((0, 1), repeat=R)
                 if sum(y) >= ev.r_min)
    assert z2_lo == pytest.approx(melhor)
    # e nenhum indivíduo viável de verdade escapa da caixa
    sp = SearchSpace.from_evaluator(ev)
    for ind in init_population(sp, 40, np.random.default_rng(5)):
        z2 = ev.static(ind.y, ind.n)["z2_km"]
        assert z2_lo - 1e-9 <= z2 <= z2_hi + 1e-9


def test_referencia_analitica_usa_baseline_e_aceita_limites_e_ancora_medida(ev):
    spec = P.analytic_reference(ev)
    assert spec.ideal[0] == 0.0 and spec.nadir[0] == pytest.approx(ev.cfg.z1_penalty_factor * ev.ref["z1"])
    assert spec.tag == ev.tag and spec.source == "analytic" and spec.ref_front is None

    ancora = P.analytic_reference(ev, measure_z1_ideal=True)
    assert 0.0 < ancora.ideal[0] < ev.ref["z1"]                            # serviço máximo espera menos que a baseline
    assert "anchor_seed" in ancora.meta

    manual = P.analytic_reference(ev, z1_bounds=(1.0, 20.0))
    assert (manual.ideal[0], manual.nadir[0]) == (1.0, 20.0)
    with pytest.raises(ValueError, match="degenerada"):
        P.analytic_reference(ev, z1_bounds=(5.0, 5.0))


def test_load_or_create_reference_cria_uma_vez_e_recusa_outro_cenario(ev, tmp_path):
    path = tmp_path / "reference.json"
    a = P.load_or_create_reference(ev, path)
    assert path.exists()
    b = P.load_or_create_reference(ev, path, z1_bounds=(1.0, 2.0))       # já existe: NÃO recalcula
    assert b == a
    outro = P.ReferenceSpec(ideal=a.ideal, nadir=a.nadir, tag="outro-cenario")
    outro.save(path)
    with pytest.raises(ValueError, match="outro cenário"):
        P.load_or_create_reference(ev, path)


# ----------------------------------------------------------------------------------- validação
def test_measure_reference_nao_altera_a_referencia_do_avaliador(ev):
    antes = dict(ev.ref)
    val = ev.measure_reference([501, 502, 503])
    assert ev.ref == antes
    assert val["seeds"] == [501, 502, 503] and val["pt_users"] > 0


def test_revalidate_usa_baseline_nas_mesmas_sementes_e_agrega(ev):
    seeds = P.validation_seeds(3, avoid=[ev.cfg.seed])
    ref = ev.measure_reference(seeds)
    sp = SearchSpace.from_evaluator(ev)
    base = sp.baseline()
    pior = Individual(base.y, np.maximum(ev.n_min, 1))                    # serviço mínimo: Z1 maior
    out = P.revalidate(ev, [base, pior], seeds, ref)

    assert len(out[0]["z1_per_seed"]) == 3
    assert out[0]["f"][0] == pytest.approx(np.mean(out[0]["z1_per_seed"]))
    assert out[0]["f"][1] == pytest.approx(ev.static(base.y, base.n)["z2_km"])    # Z2 exato
    assert out[0]["feasible"] and out[0]["measured"]
    assert out[1]["f"][0] >= out[0]["f"][0] or out[1]["f"][1] < out[0]["f"][1]

    # a referência passada é de fato a usada: se ela exige o dobro de usuários, a cobertura quebra
    exigente = dict(ref, pt_users=ref["pt_users"] * 2)
    assert not P.revalidate(ev, [base], seeds, exigente)[0]["feasible"]
