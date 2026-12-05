"""Testes da P1 (tools/run_p1.py + src/p1_analysis.py) SEM MATSim.

Parte 1: análises puras conferidas contra a teoria (N do guia, falsa rejeição normal, estabilização,
         custo do plano de 375 h) e contra o avaliador (Z1 dos eventos).
Parte 2: fluxo completo com o simulador sintético ``MockMatsim`` num cenário sintético pequeno:
         estágios, retomada pelo cache, determinismo, falha isolada e relatório parcial.
Rodar: python -m pytest tests/test_p1.py -q
"""
import gzip
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE.parent / "tools"), str(HERE)]
import p1_analysis as A                                  # noqa: E402
import run_p1                                            # noqa: E402
from evaluator import EvalConfig, Evaluator, MatsimFailed, events_metrics  # noqa: E402
from make_scenario import build                          # noqa: E402

BANDS = lambda t: 0 if t < 9 * 3600 else (1 if t < 16 * 3600 else 2)     # noqa: E731


# =====================================================================================
# Parte 1: análises puras
# =====================================================================================
def test_required_n_reproduz_o_exemplo_do_guia():
    assert A.required_n(0.8, 0.05, 0.95) == 984               # guia, R02: CVw=0,8, ε=5%, 95%
    assert A.achieved_eps(984, 0.8, 0.95) == pytest.approx(0.05, rel=0.01)
    assert A.required_n(None) is None


def test_ms_usa_ddof_1_e_ignora_none():
    r = A.ms([1.0, 2.0, 3.0, None])
    assert r["n"] == 3 and r["mean"] == 2.0 and r["sd"] == pytest.approx(1.0)
    assert A.ms([5.0])["sd"] is None and A.ms([])["n"] == 0


EVENTS = """<events version="1.0">
<event time="10.0" type="TransitDriverStarts" driverId="d1" vehicleId="bus1" transitLineId="L1" transitRouteId="r" departureId="x"/>
<event time="11.0" type="TransitDriverStarts" driverId="d2" vehicleId="bus2" transitLineId="L2" transitRouteId="r" departureId="y"/>
<event time="12.0" type="PersonEntersVehicle" person="d1" vehicle="bus1"/>
<event time="100.0" type="waitingForPt" agent="p0" atStop="s" destinationStop="t"/>
<event time="200.0" type="waitingForPt" agent="p1" atStop="s" destinationStop="t"/>
<event time="220.0" type="PersonEntersVehicle" person="p0" vehicle="bus1"/>
<event time="500.0" type="PersonEntersVehicle" person="p1" vehicle="bus1"/>
<event time="30000.0" type="waitingForPt" agent="p2" atStop="s" destinationStop="t"/>
<event time="30600.0" type="PersonEntersVehicle" person="p2" vehicle="bus2"/>
<event time="39000.0" type="waitingForPt" agent="p3" atStop="s" destinationStop="t"/>
<event time="40000.0" type="PersonEntersVehicle" person="p3" vehicle="bus2"/>
<event time="41000.0" type="waitingForPt" agent="preso" atStop="s" destinationStop="t"/>
</events>"""


def _write_events(d, text=EVENTS):
    d.mkdir(parents=True, exist_ok=True)
    f = d / "output_events.xml.gz"
    with gzip.open(f, "wt") as g:
        g.write(text)
    return f


def test_analyze_events_bate_com_o_z1_do_avaliador(tmp_path):
    f = _write_events(tmp_path)
    a = A.analyze_events(f, BANDS, 3)
    ref = events_metrics(tmp_path)
    assert a["n_boardings"] == ref["boardings"] == 4
    assert a["pt_users"] == ref["pt_users"] == 4
    assert a["wait_mean_min"] == pytest.approx(ref["wait_s"] / ref["boardings"] / 60)     # mesmo Z1 do projeto
    assert a["unserved"] == 1                                                               # 'preso' nunca embarca
    assert [b["boardings"] for b in a["by_band"]] == [3, 1, 0]                              # p3 embarca na faixa 1
    assert a["by_line"]["L1"]["boardings"] == 2 and a["by_line"]["L2"]["boardings"] == 2
    assert a["by_line"]["L2"]["by_band"] == [1, 1, 0]
    assert a["cv_w"] == pytest.approx(np.std(a["waits_s"], ddof=1) / np.mean(a["waits_s"]))


def test_fingerprint_ignora_ordem_mas_a_sequencia_nao(tmp_path):
    lines = EVENTS.splitlines()
    head, body, tail = lines[0], lines[1:-1], lines[-1]
    f1 = _write_events(tmp_path / "a")
    f2 = _write_events(tmp_path / "b", "\n".join([head, *reversed(body), tail]))
    f3 = _write_events(tmp_path / "c")
    a, b, c = (A.analyze_events(f, BANDS, 3) for f in (f1, f2, f3))
    assert a["fp_set"] == b["fp_set"] and a["fp_seq"] != b["fp_seq"]
    assert a["fp_set"] == c["fp_set"] and a["fp_seq"] == c["fp_seq"]
    altered = EVENTS.replace('time="500.0"', 'time="501.0"')
    assert A.analyze_events(_write_events(tmp_path / "d", altered), BANDS, 3)["fp_set"] != a["fp_set"]


def test_read_score_series_aceita_separadores(tmp_path):
    (tmp_path / "scorestats.csv").write_text("ITERATION;avg. EXECUTED;avg. WORST\n0;-10,5;0\n1;-9,5;0\n")
    assert A.read_score_series(tmp_path) == {0: -10.5, 1: -9.5}
    (tmp_path / "scorestats.csv").write_text("iteration,avg_executed,avg_worst\n0,-10.5,0\n1,-9.5,0\n")
    assert A.read_score_series(tmp_path) == {0: -10.5, 1: -9.5}


def test_stabilization_iteration():
    its = list(range(30))
    decay = [10 + 20 * np.exp(-0.4 * i) for i in its]
    k = A.stabilization_iteration(decay, its, w=3, tol_rel=0.05)
    assert 6 <= k <= 12                                              # a cauda fica dentro de 5% do valor final
    assert A.stabilization_iteration([1.0, 2.0, 3.0], [0, 1, 2]) is None            # curta demais
    assert A.stabilization_iteration([5.0] * 20, list(range(20))) == 2              # constante: 1ª janela completa
    rising = list(np.linspace(1, 100, 20))
    assert A.stabilization_iteration(rising, list(range(20)), tol_rel=0.01) is None   # tendência: nunca estabiliza


def _normal_rows(n, sd_score, sd_users=0.0, seed=1):
    rng = np.random.default_rng(seed)
    return [dict(sol="baseline", seed=i, avg_wait=4 + rng.normal(0, 0.3), avg_score=-10 + rng.normal(0, sd_score),
                 pt_users=30 + (rng.normal(0, sd_users) if sd_users else 0.0), n_agents=30, n_boardings=30)
            for i in range(n)]


def test_falsa_rejeicao_empirica_bate_com_a_teoria_normal():
    rows = _normal_rows(600, 0.25)
    fr = A.baseline_false_reject([r["avg_score"] for r in rows], [r["pt_users"] for r in rows],
                                 delta=0.05, kappa=0.95, r=1, k_ref=3, n_draws=40000, seed=3)
    # σ_dif = 0,25·√(1+1/3) = 0,2887; margem = 0,05·10 = 0,5 -> P(Z > 1,732) ≈ 4,2%
    assert fr["score"] == pytest.approx(0.042, abs=0.012)
    assert fr["coverage"] == 0.0
    assert A.baseline_false_reject([1, 2, 3], [1, 1, 1], delta=.05, kappa=.95, r=2, k_ref=3) is None


def test_analyze_noise_razao_e_status_acompanham_a_teoria():
    rows = _normal_rows(600, 0.25)
    nz = A.analyze_noise(rows, delta=0.05, kappa=0.95, r=1, k_ref=3, n_draws=3000)
    # razão = z·σ·√(1+1/3)/(δ·|ref|) = 1,645·0,2887/0,5 ≈ 0,95 -> limítrofe, e a falsa rejeição ≈ 4–5% (coerente)
    assert nz["worst_ratio"] == pytest.approx(0.95, abs=0.08) and nz["status"] == "limitrofe"
    ok = A.analyze_noise(_normal_rows(600, 0.10), delta=0.05, kappa=0.95, r=1, k_ref=3)
    assert ok["status"] == "ok" and ok["r_recommended"] == 1
    bad = A.analyze_noise(_normal_rows(600, 0.40), delta=0.05, kappa=0.95, r=1, k_ref=3)
    assert bad["status"] == "falha" and bad["r_recommended"] > 1
    # com o R recomendado a razão cai abaixo de 1
    again = A.analyze_noise(_normal_rows(600, 0.40), delta=0.05, kappa=0.95, r=bad["r_recommended"], k_ref=3)
    assert again["worst_ratio"] <= 1.0 + 1e-9
    # δ mínimo com R=1 é exatamente o que leva a razão a 1
    again = A.analyze_noise(_normal_rows(600, 0.40), delta=bad["grid"]["1"]["delta_min"], kappa=0.95, r=1, k_ref=3)
    assert again["worst_ratio"] == pytest.approx(1.0, abs=1e-6)
    # ruído tão alto que só a referência de 3 sementes já estoura a margem: nenhum R resolve (pede mais sementes na baseline)
    hopeless = A.analyze_noise(_normal_rows(600, 0.60), delta=0.05, kappa=0.95, r=1, k_ref=3)
    assert hopeless["r_recommended"] is None
    assert A.analyze_noise(_normal_rows(600, 0.60), delta=0.05, kappa=0.95, r=1, k_ref=30)["r_recommended"] is not None


def test_analyze_noise_cobertura_discreta_e_referencia_ausente():
    rows = _normal_rows(10, 0.1)
    nz = A.analyze_noise(rows, delta=0.05, kappa=0.95, r=1, k_ref=3)
    assert nz["margins"]["tolerated_user_losses"] == 1                     # 30 usuários, κ=0,95: tolera perder 1
    assert nz["margins"]["coverage_resolution_pp"] == pytest.approx(100 / 30)
    assert "error" in A.analyze_noise([dict(r, sol="x") for r in rows], ref="baseline")
    assert "error" in A.analyze_noise(rows[:1])


def test_crn_detecta_semente_compartilhada():
    rng = np.random.default_rng(0)
    rows = []
    for sd in range(10):
        shared = rng.normal(0, 1.0)
        for sol, off in (("baseline", 0.0), ("outra", 2.0)):
            rows.append(dict(sol=sol, seed=sd, avg_wait=4 + off + shared + rng.normal(0, 0.05),
                             avg_score=-10 + rng.normal(0, 1), pt_users=30, n_agents=30, n_boardings=30))
    crn = A.crn_analysis(rows)
    assert crn["avg_wait"]["mean_corr"] > 0.9 and crn["avg_wait"]["mean_var_ratio"] < 0.1


def test_custo_dos_planos_do_guia():
    h = A.project_hours(60.0 / 4)                                          # 1 min por simulação, 4 em paralelo
    assert h["completo (3 alg × 30 exec × 1000 sim)"] == pytest.approx(375.0)
    assert h["realista (3 alg × 10 exec × 400 sim)"] == pytest.approx(50.0)
    assert A.project_hours(None)["completo (3 alg × 30 exec × 1000 sim)"] is None


def test_effective_seconds_e_timing_stats():
    b = [dict(stage="noise", workers=4, n_fresh=40, wall_s=600.0), dict(stage="timing", workers=1, n_fresh=4, wall_s=240.0),
         dict(stage="noise", workers=4, n_fresh=0, wall_s=1.0)]
    assert A.effective_seconds(b, 4) == pytest.approx(15.0)
    assert A.effective_seconds(b, 1) == pytest.approx(60.0)
    assert A.effective_seconds([]) is None
    ts = A.timing_stats(list(range(1, 11)))
    assert ts["median_s"] == 5.5 and ts["p90_s"] == pytest.approx(9.1) and ts["n"] == 10


def test_compare_runs():
    sim = dict(avg_wait=4.0, avg_score=-10.0, pt_users=30, n_boardings=30)
    d = dict(fp_set="aa", fp_seq="bb")
    same = A.compare_runs(dict(sim=sim, detail=d), dict(sim=dict(sim), detail=dict(d)))
    assert same["identical_metrics"] and same["identical_event_set"] and same["identical_event_order"]
    diff = A.compare_runs(dict(sim=sim, detail=d), dict(sim=dict(sim, avg_wait=4.1), detail=dict(fp_set="zz", fp_seq="bb")))
    assert not diff["identical_metrics"] and not diff["identical_event_set"]
    none = A.compare_runs(dict(sim=sim, detail=None), dict(sim=sim, detail=None))
    assert none["identical_metrics"] and not none["events_compared"]


def test_inert_genes():
    mask = np.array([[1, 1, 1], [1, 0, 0]], bool)
    inert, total = A.inert_genes(mask, {"a": [10.0, 0.0, 0.5], "b": [3.0, 0, 0]}, ["a", "b"], min_boardings=1.0)
    assert total == 4 and inert == [(0, 1), (0, 2)]


def _series(level, tail_noise, seed, n=30):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        decay = 6 * np.exp(-0.35 * i)
        noise = rng.normal(0, tail_noise if i < 0.8 * n else tail_noise * level)
        out.append(dict(it=i, z1=4 + decay + noise, score=-10 - decay + noise, users=30))
    return out


def test_resultados_identicos_entre_sementes_sao_sinalizados():
    rows = [dict(sol=s, seed=sd, avg_wait=v, avg_score=98.0 - v, pt_users=29, n_agents=30, n_boardings=29)
            for s, v in (("baseline", 3.37), ("n_min", 3.64)) for sd in (1, 2, 3)]
    nz = A.analyze_noise(rows, delta=0.05, kappa=0.95, r=1, k_ref=3)
    assert nz["seed_invariant"] is True and nz["status"] == "ok" and nz["r_recommended"] == 1
    assert nz["z1_vs_baseline"] == {}                                  # sem variância não há teste t
    varied = A.analyze_noise(_normal_rows(10, 0.2), delta=0.05, kappa=0.95, r=1, k_ref=3)
    assert varied["seed_invariant"] is False


def test_convergence_e_recomendacao_do_corte_de_inovacao():
    runs = ([dict(variant="as_is", seed=s, series=_series(1.0, 0.4, s)) for s in range(5)] +
            [dict(variant="cut80", seed=s, series=_series(0.1, 0.4, s + 100)) for s in range(5)])
    an = A.convergence_analysis(runs)
    m = an["as_is"]["metrics"]["z1"]
    assert m["within_sd_tail"] > an["cut80"]["metrics"]["z1"]["within_sd_tail"]
    assert m["by_window"]["5"]["between_sd"] < m["by_window"]["1"]["between_sd"]        # média das últimas reduz o ruído
    rec = A.recommend_convergence(an, 10)
    assert rec["variant"] == "cut80" and rec["last_iteration"] >= rec["stabilization_it"]
    assert A.recommend_convergence({}, 10) is None
    short = A.convergence_analysis([dict(variant="as_is", seed=1, series=_series(1, 0.1, 1, n=4))])
    assert "error" in short["as_is"]


# =====================================================================================
# Parte 2: fluxo completo com o simulador sintético
# =====================================================================================
CONFIG = """<?xml version="1.0" ?>
<!DOCTYPE config SYSTEM "http://www.matsim.org/files/dtd/config_v2.dtd">
<config>
<module name="global"><param name="randomSeed" value="4711"/><param name="numberOfThreads" value="4"/></module>
<module name="network"><param name="inputNetworkFile" value="network.xml.gz"/></module>
<module name="plans"><param name="inputPlansFile" value="plans.xml"/></module>
<module name="controller"><param name="outputDirectory" value="out"/><param name="lastIteration" value="10"/></module>
<module name="transit"><param name="transitScheduleFile" value="x"/><param name="vehiclesFile" value="x"/></module>
<module name="scoring"><parameterset type="scoringParameters">
  <parameterset type="activityParams"><param name="activityType" value="home"/></parameterset>
  <parameterset type="activityParams"><param name="activityType" value="school"/></parameterset>
</parameterset></module>
<module name="replanning">
  <parameterset type="strategysettings"><param name="strategyName" value="STMStrategy"/><param name="subpopulation" value="student"/></parameterset>
  <parameterset type="strategysettings"><param name="strategyName" value="ChangeExpBeta"/><param name="subpopulation" value="non-student"/></parameterset>
</module>
</config>"""


def make_project(tmp_path, n_agents=30):
    sc = build(tmp_path / "scenario")
    rng = np.random.default_rng(5)
    people = []
    for i in range(n_agents):
        t = int(5.4 * 3600 + rng.uniform(0, 1.5 * 3600))
        sub = "student" if i % 2 else "non-student"
        people.append(f'<person id="p{i}"><attributes><attribute name="subpopulation" class="java.lang.String">{sub}</attribute></attributes>'
                      f'<plan selected="yes"><activity type="home" link="1000" end_time="{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}"/>'
                      '<leg mode="pt"/><activity type="school" link="1001"/></plan></person>')
    (sc / "plans.xml").write_text("<population>" + "".join(people) + "</population>")
    (sc / "config.xml").write_text(CONFIG)
    return sc


def args_for(tmp_path, stage, *extra, seeds=(1, 2, 3, 4, 5, 6)):
    sc = tmp_path / "scenario"
    return [stage, "--mock", "--scenario", str(sc), "--runs", str(tmp_path / "runs"), "--seeds", *map(str, seeds),
            "--demand-seeds", "2", "--conv-seeds", "2", "--conv-iterations", "12", "--workers", "2", *extra]


def test_fluxo_completo_gera_artefatos_e_relatorio(tmp_path):
    make_project(tmp_path)
    ctx = run_p1.main(args_for(tmp_path, "all"))
    p1 = ctx.p1
    for f in ("scenario.json", "demand.json", "determinism.json", "noise.json", "noise_rows.csv", "convergence.json",
              "convergence.csv", "timing_batches.jsonl", "p1_summary.json", "p1_report.md", "p1_args.json"):
        assert (p1 / f).exists(), f
    S = json.loads((p1 / "p1_summary.json").read_text())
    assert S["mock"] is True and S["noise"]["n_rows"] == 5 * 6
    assert all(s == "feito" for _, s in S["checklist"])
    assert S["R20"]["status"] == "passa"
    assert S["R01"]["status"] == "confirmado"            # todas as saídas na faixa 0; as faixas 1 e 2 não têm embarque
    dm = S["demand"]
    assert dm["boardings_by_band"][1] == 0 and dm["boardings_by_band"][2] == 0 and len(dm["inert_genes"]) > 0
    assert dm["z2_free_gain_pct"] > 0
    assert S["scenario"]["genes_in_bands_without_departures"] > 0
    assert S["scenario"]["checks"][3]["ok"] is True       # links existem na rede
    rep = (p1 / "p1_report.md").read_text()
    assert "MOCK" in rep and "## 3. Ruído entre sementes" in rep and "## 6. Valores calculados" in rep
    assert S["convergence"]["cut_param_effective"] is True


def test_retomada_usa_o_cache_e_nao_resimula(tmp_path):
    make_project(tmp_path)
    ctx = run_p1.main(args_for(tmp_path, "noise"))
    first = json.loads((ctx.p1 / "noise.json").read_text())
    assert first["batch"]["n_fresh"] == 30
    ctx = run_p1.main(args_for(tmp_path, "noise"))
    second = json.loads((ctx.p1 / "noise.json").read_text())
    assert second["batch"]["n_fresh"] == 0
    assert [(r["sol"], r["seed"], r["avg_wait"]) for r in first["rows"]] == [(r["sol"], r["seed"], r["avg_wait"]) for r in second["rows"]]
    assert all(r["unserved"] is not None for r in second["rows"])          # o detalhe sobrevive ao cache


def test_demand_refaz_numa_pasta_a_parte_quando_o_cache_nao_tem_detalhe(tmp_path):
    make_project(tmp_path)
    ctx = run_p1.Ctx(run_p1.parse(args_for(tmp_path, "demand")))
    plain = ctx.make_ev(ctx.runs)
    plain.runner = plain.runner.inner                                      # simula a P0: sem p1_detail.json
    for s in (1, 2):
        plain.simulate(plain.y0, plain.n0, s)
    assert not list(ctx.runs.glob("*/p1_detail.json"))
    out = run_p1.stage_demand(ctx)
    assert (ctx.p1 / "detail_runs").exists() and len(list((ctx.p1 / "detail_runs").glob("*/p1_detail.json"))) == 2
    assert out["boardings_mean"] == 30 and out["n_required"] > 0
    lines = (ctx.runs / "dataset.jsonl").read_text().splitlines()
    assert len(lines) == 2                                                 # nada duplicado no dataset de treino


def test_determinismo_detecta_nao_determinismo_e_isola_threads(tmp_path):
    make_project(tmp_path)
    ctx = run_p1.Ctx(run_p1.parse(args_for(tmp_path, "determinism", "--mock-nondeterministic")))
    out = run_p1.stage_determinism(ctx)
    assert out["deterministic"] is False and out["deterministic_single_thread"] is False
    assert not out["default"]["identical_event_set"]
    ctx = run_p1.Ctx(run_p1.parse(args_for(tmp_path, "determinism")))
    (ctx.p1 / "determinism.json").unlink()
    for d in ctx.p1.glob("det*"):
        shutil.rmtree(d)
    assert run_p1.stage_determinism(ctx)["deterministic"] is True


def test_falha_de_uma_simulacao_nao_derruba_o_estudo(tmp_path):
    make_project(tmp_path)

    class Flaky(run_p1.MockMatsim):
        def __call__(self, config_path, run_dir):
            if 'name="randomSeed" value="3"' in Path(config_path).read_text():
                raise MatsimFailed("semente 3 explodiu")
            return super().__call__(config_path, run_dir)

    orig = run_p1.MockMatsim
    run_p1.MockMatsim = Flaky
    try:
        ctx = run_p1.main(args_for(tmp_path, "noise"))
    finally:
        run_p1.MockMatsim = orig
    out = json.loads((ctx.p1 / "noise.json").read_text())
    assert len(out["failures"]) == 5 and len(out["rows"]) == 25 and all(f["seed"] == 3 for f in out["failures"])
    S = run_p1.stage_report(ctx)
    assert dict(S["checklist"])["Desvio de Z1, score e usuários, 5 soluções x sementes (G1)"] == "parcial"
    assert "ruído parcial" in (ctx.p1 / "p1_report.md").read_text()


def test_relatorio_parcial_mostra_pendencias(tmp_path):
    make_project(tmp_path)
    run_p1.main(args_for(tmp_path, "scenario"))
    ctx = run_p1.main(args_for(tmp_path, "report"))
    S = json.loads((ctx.p1 / "p1_summary.json").read_text())
    assert S["G1"]["status"] == "pendente" and S["G3"]["status"] == "pendente" and S["R01"]["status"] == "pendente"
    status = dict(S["checklist"])
    assert status["Validação estática do cenário"] == "feito" and status["Estudo de demanda por faixa (R01)"] == "pendente"
    assert "Falta:" in (ctx.p1 / "p1_report.md").read_text()


def test_report_pode_ser_refeito_com_outras_tolerancias_sem_simular(tmp_path):
    make_project(tmp_path)
    run_p1.main(args_for(tmp_path, "all"))
    n_before = len(list((tmp_path / "runs").glob("*/result.json")))
    ctx = run_p1.main(args_for(tmp_path, "report", "--delta", "0.5", "--kappa", "0.5", "--search-R", "3"))
    assert len(list((tmp_path / "runs").glob("*/result.json"))) == n_before
    S = json.loads((ctx.p1 / "p1_summary.json").read_text())
    assert S["params"]["delta"] == 0.5 and S["G1"]["status"] == "passa"      # tolerâncias folgadas: o ruído cabe


def test_solucoes_do_ruido_sao_validas_e_distintas(tmp_path):
    make_project(tmp_path)
    ctx = run_p1.Ctx(run_p1.parse(args_for(tmp_path, "noise")))
    ev = ctx.ev_main()
    sols, meta = run_p1.build_solutions(ev)
    assert set(sols) == set(run_p1.SOLUTIONS)
    keys = {ev.key(y, n, 1) for y, n in sols.values()}
    assert len(keys) == 5                                                  # cinco fenótipos diferentes
    assert meta["sem_forte"] != meta["sem_fraca"]
    y, n = sols["n_min"]
    assert (n[ev.base.mask] == ev.n_min[ev.base.mask]).all() and sols["sem_forte"][0].sum() == ev.base.L - 1


def test_demand_nao_conclui_o_r01_sem_o_mapa_embarque_linha(tmp_path):
    """Sem TransitDriverStarts nenhum embarque tem linha: todos os genes pareceriam sem efeito (falso alarme)."""
    make_project(tmp_path)

    class SemDriverStarts(run_p1.MockMatsim):
        def __call__(self, config_path, run_dir):
            super().__call__(config_path, run_dir)
            for f in Path(run_dir).glob("output/**/*events.xml.gz"):
                with gzip.open(f, "rt") as g:
                    txt = g.read()
                with gzip.open(f, "wt") as g:
                    g.write("\n".join(x for x in txt.splitlines() if "TransitDriverStarts" not in x))

    orig = run_p1.MockMatsim
    run_p1.MockMatsim = SemDriverStarts
    try:
        ctx = run_p1.main(args_for(tmp_path, "demand"))
    finally:
        run_p1.MockMatsim = orig
    dm = json.loads((ctx.p1 / "demand.json").read_text())
    assert dm["line_mapping_ok"] is False and dm["inert_genes"] == [] and dm["z2_free_gain_pct"] is None
    assert sum(dm["boardings_by_band"]) > 0                                  # a contagem por faixa continua valendo
    S = run_p1.stage_report(ctx)
    assert S["R01"]["status"] == "inconclusivo"


def test_convergencia_sem_variacao_entre_sementes_decide_pelo_sd_dentro_da_execucao():
    def det(level):                       # série determinística: igual em todas as sementes
        rng = np.random.default_rng(7)
        return [dict(it=i, z1=4 + 6 * np.exp(-0.35 * i) + rng.normal(0, 0.3 if i < 24 else 0.3 * level),
                     score=98 - 6 * np.exp(-0.35 * i), users=29) for i in range(30)]
    runs = [dict(variant="as_is", seed=1, series=det(1.0)), dict(variant="cut80", seed=1, series=det(0.05))]
    rec = A.recommend_convergence(A.convergence_analysis(runs), 10)         # 1 semente: ρ e sd entre sementes não existem
    assert rec["variant"] == "cut80" and "dentro da execução" in rec["basis"] and rec["stabilization_it"] is not None
    same = [dict(variant=v, seed=s, series=det(1.0 if v == "as_is" else 0.05)) for v in ("as_is", "cut80") for s in (1, 2)]
    rec2 = A.recommend_convergence(A.convergence_analysis(same), 10)        # 2 sementes idênticas: sd entre sementes = 0
    assert rec2["variant"] == "cut80" and "dentro da execução" in rec2["basis"]


def test_estudo_com_simulador_insensivel_a_semente_gera_relatorio_coerente(tmp_path):
    """Caso real do projeto: a semente não muda nenhuma métrica. O G1 passa, mas o relatório precisa dizer por quê."""
    import re
    make_project(tmp_path)

    class IgnoraSemente(run_p1.MockMatsim):
        def __call__(self, config_path, run_dir):
            cfg = Path(config_path)
            fixed = cfg.with_name(cfg.name + ".fixa")
            fixed.write_text(re.sub(r'(name="randomSeed" value=")\d+', r"\g<1>4711", cfg.read_text()))
            try:
                return super().__call__(fixed, run_dir)
            finally:
                fixed.unlink()

    orig = run_p1.MockMatsim
    run_p1.MockMatsim = IgnoraSemente
    try:
        run_p1.main(args_for(tmp_path, "noise", seeds=(1, 2, 3)))
        ctx = run_p1.main(args_for(tmp_path, "report", seeds=(1, 2, 3)))
    finally:
        run_p1.MockMatsim = orig
    S = json.loads((ctx.p1 / "p1_summary.json").read_text())
    assert S["noise"]["seed_invariant"] is True and S["G1"]["status"] == "passa" and "SEM ruído de semente" in S["G1"]["detail"]
    assert S["noise"]["z1_vs_baseline"] == {}
    rep = (ctx.p1 / "p1_report.md").read_text()
    assert "Nenhuma métrica varia com a semente" in rep and "p = 1e-" not in rep
