"""Testes do avaliador completo (Evaluator) SEM MATSim: um runner falso lê o schedule decodificado
e escreve fitness.json (schema 2) + scorestats.csv + matsim.log como o Java faria.

Rodar: python -m pytest tests -q
"""
import gzip
import json
import importlib.util
import os
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from lxml import etree

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
import evaluator as E
from decoder import Baseline, plan
from evaluator import (EvalConfig, EvaluationError, Evaluator, MatsimFailed, build_command, check_stm_log,
                       headways, load_link_lengths, read_fitness, read_score_stats, write_config)
from make_scenario import build

TOOL = HERE.parent / "tools" / "extract_link_lengths.py"
TEMPLATE = """<?xml version="1.0" ?>
<!DOCTYPE config SYSTEM "http://www.matsim.org/files/dtd/config_v2.dtd">
<config>
<module name="transit"><param name="transitScheduleFile" value="x"/><param name="vehiclesFile" value="x"/></module>
<module name="network"><param name="inputNetworkFile" value="net.xml"/></module>
<module name="plans"><param name="inputPlansFile" value="p.xml"/></module>
<module name="controller"><param name="outputDirectory" value="o"/><param name="lastIteration" value="10"/></module>
<module name="global"><param name="randomSeed" value="1"/><param name="numberOfThreads" value="1"/></module>
<module name="STM"><param name="stmInfoDir" value="stm_info"/></module>
</config>"""


PLANS_100 = "<population>" + "".join(f'<person id="p{i}"/>' for i in range(100)) + "</population>"


# ------------------------------------------------------------------ runner falso
class FakeMatsim:
    """Mundo sintético em nível de rotas: mais partidas -> menos espera; cada rota que some tira
    usuários de PT; score NEGATIVO (testa a tolerância com |base|). Conta as chamadas."""

    def __init__(self, schema=2, stm_routes=10, fail=False, score_in_stats=None, events=True, fitness=True,
                 fitness_text=None, base_routes=8):
        self.calls, self.schema, self.stm_routes, self.fail, self.score_in_stats = [], schema, stm_routes, fail, score_in_stats
        self.events, self.fitness, self.fitness_text, self.cfgs = events, fitness, fitness_text, []
        self.base_routes = base_routes

    def __call__(self, config_path, run_dir):
        self.calls.append(Path(run_dir).name)
        t = etree.parse(str(config_path))
        self.cfgs.append((Path(config_path), {p.get("name"): p.get("value") for p in t.iter("param")}))
        if self.fail:
            raise MatsimFailed("simulado")
        root = etree.parse(str(Path(run_dir) / "transitSchedule.xml")).getroot()
        deps = len(root.findall(".//departure"))
        routes = len(root.findall(".//transitRoute"))
        missing_r = max(0, self.base_routes - routes)
        out = Path(run_dir) / "output"
        out.mkdir(exist_ok=True)
        score = -50 + 0.01 * deps - 1.0 * missing_r
        users = max(1, 100 - 10 * missing_r)
        fit = {"objectives": {"avg_wait_time": 1000.0 / max(deps, 1), "vehicle_distance": float(deps)},
               "constraints": {"avg_score": score + 999, "coverage": 1.0, "max_load_ratio": 0.0,
                               "active_routes": routes, "max_headway": 600.0}}
        if self.schema >= 2:
            fit = {"schema": 2, **fit, "counts": {"n_agents": 100, "pt_users": users,
                                                  "n_boardings": users}}
        if self.fitness:
            (out / "fitness.json").write_text(self.fitness_text if self.fitness_text is not None else json.dumps(fit))
        if self.events:
            wait_s = 60.0 * 1000.0 / max(deps, 1)
            ev = ['<?xml version="1.0" encoding="utf-8"?>', '<events version="1.0">',
                  '<event time="10.0" type="PersonEntersVehicle" person="pt_drv_1" vehicle="bus1"/>']      # motorista
            for i in range(users):
                ev.append(f'<event time="{1000 + i}.0" type="waitingForPt" agent="p{i}" atStop="s1" destinationStop="s2"/>')
                ev.append(f'<event time="{1000 + i + wait_s}" type="PersonEntersVehicle" person="p{i}" vehicle="bus1"/>')
            for i in range(5):                                                                              # nunca embarcam
                ev.append(f'<event time="{2000 + i}.0" type="waitingForPt" agent="stuck{i}" atStop="s1" destinationStop="s2"/>')
            ev.append("</events>")
            with gzip.open(out / "output_events.xml.gz", "wt") as g:
                g.write("\n".join(ev))
        s = score if self.score_in_stats is None else self.score_in_stats
        (out / "scorestats.csv").write_text(f"iteration;avg_executed;avg_worst;avg_average;avg_best\n9;{s - 1};0;0;0\n10;{s};0;0;0\n")
        (Path(run_dir) / "matsim.log").write_text(
            f"INFO ...\n[STM_INFO] seed: n_routes={self.stm_routes} paradas, loading=12 paradas\n")
        (out / "ITERS").mkdir(exist_ok=True)
        (out / "ITERS" / "big.txt").write_text("x")


# ------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def sc(tmp_path_factory):
    return build(tmp_path_factory.mktemp("sint"))


@pytest.fixture(scope="module")
def base(sc):
    return Baseline(sc / "schedule.xml", sc / "vehicles.xml")


@pytest.fixture(scope="module")
def lengths(sc, tmp_path_factory):
    out = tmp_path_factory.mktemp("ll") / "link_lengths.csv"
    subprocess.run([sys.executable, str(TOOL), str(sc / "network.xml.gz"), str(sc / "schedule.xml"), str(out)],
                   check=True, capture_output=True)
    return load_link_lengths(out)


def make_ev(base, lengths, sc, tmp_path, runner=None, **cfg):
    (tmp_path / "config.xml").write_text(TEMPLATE)
    (tmp_path / "plans.xml").write_text(PLANS_100)
    cfg.setdefault("metrics_source", "fitness_json")
    ev = Evaluator(base, lengths, tmp_path / "config.xml", sc / "network.xml.gz", tmp_path / "plans.xml",
                   runs_dir=tmp_path / "runs", cfg=EvalConfig(**cfg), runner=runner or FakeMatsim())
    ev.calibrate()
    return ev


# ------------------------------------------------------------------ camada estática
def test_headways_baseline_e_metade_dos_onibus(base):
    y, n = base.encode_baseline()
    hw = headways(base, plan(base, y, n)[0])
    l, h = next(k for k in hw if base.mask[k] and base.c0[k] > 5)
    w0, W = base.window[(l, h)]
    assert hw[(l, h)] == pytest.approx(W / base.c0[(l, h)], rel=0.02)       # intervalo = W / nº de partidas
    n2 = n.copy()
    n2[l, h] = max(1, n[l, h] // 2)
    hw2 = headways(base, plan(base, y, n2)[0])
    assert hw2[(l, h)] > 1.5 * hw[(l, h)]                                  # menos ônibus -> intervalo maior


def test_headway_de_partida_unica_usa_a_janela(base):
    deps = [dict(r=0, h=0, dep=1000.0)]
    assert headways(base, deps)[(0, 0)] == base.window[(0, 0)][1]


def test_limites_de_headway_cabem_a_baseline(base, lengths, sc, tmp_path):
    ev = make_ev(base, lengths, sc, tmp_path)
    for k, lim in ev.hw_lim.items():
        assert ev.hw0[k] <= lim <= max(ev.hw0[k], 3600.0)                 # baseline sempre viável; teto de 60 min
    assert ev.r_min == 4 and ev.r_max == 8                                 # ceil(0.5*8), R


def test_n_min_e_exato_para_o_headway(base, lengths, sc, tmp_path):
    """No n_min o gene respeita o headway; um a menos (se > 1) viola. n >= n_min deixa tudo viável."""
    ev = make_ev(base, lengths, sc, tmp_path)
    y, n0 = base.encode_baseline()
    for (r, h), lim in ev.hw_lim.items():
        k = ev.n_min[r, h]
        n = n0.copy(); n[r, h] = k
        assert headways(base, plan(base, y, n)[0])[(r, h)] <= lim + 1e-6
        if k > 1:
            n[r, h] = k - 1
            assert headways(base, plan(base, y, n)[0])[(r, h)] > lim
    rnd = np.random.default_rng(1)
    for _ in range(30):
        n = np.where(base.mask, np.maximum(rnd.integers(1, base.n_max.max() + 1, size=n0.shape), ev.n_min), 0)
        n = np.minimum(n, base.n_max[:, None])
        assert max(ev.static_constraints(ev.static(y, n)).values()) <= 0


def test_headway_inatingivel_avisa(base, lengths, sc, tmp_path):
    with pytest.raises(EvaluationError, match="inatingível"):
        make_ev(base, lengths, sc, tmp_path, headway_max_s=5.0)


def test_headway_escalar(base, lengths, sc, tmp_path):
    ev = make_ev(base, lengths, sc, tmp_path, headway_max_s=1234.0)
    assert set(ev.hw_lim.values()) == {1234.0}


# ------------------------------------------------------------------ avaliação
def test_baseline_e_viavel_e_z2_bate_com_fleet_km(base, lengths, sc, tmp_path):
    ev = make_ev(base, lengths, sc, tmp_path)
    r = ev.evaluate(*base.encode_baseline())
    assert r.feasible and r.cv == 0 and r.measured and r.status == "cached"     # calibrate já simulou
    assert r.f[1] == pytest.approx(ev.static(*base.encode_baseline())["z2_km"])
    assert set(r.g) == set(E.G_KEYS) and r.g["score"] == pytest.approx(-0.05)    # 5% de folga, base < 0


def test_score_negativo_usa_modulo_da_base(base, lengths, sc, tmp_path):
    """base = -48; com 0.95*base o limite seria -45,6 (exigiria MELHORAR). Com |base|: -50,4."""
    ev = make_ev(base, lengths, sc, tmp_path)
    b = ev.ref["score"]
    assert b < 0
    ok = ev.sim_constraints(dict(avg_score=b - 0.04 * abs(b), pt_users=ev.ref["pt_users"], max_load_ratio=0.0))
    ruim = ev.sim_constraints(dict(avg_score=b - 0.06 * abs(b), pt_users=ev.ref["pt_users"], max_load_ratio=0.0))
    assert ok["score"] < 0 < ruim["score"]


def test_desativar_linha_viola_cobertura(base, lengths, sc, tmp_path):
    ev = make_ev(base, lengths, sc, tmp_path)
    y, n = base.encode_baseline()
    y[0] = 0                                                  # 80 usuários de 100 -> cobertura 0,8 < 0,95
    r = ev.evaluate(y, n)
    assert r.status == "ok" and not r.feasible
    assert r.g["coverage"] > 0 and r.g["R_min"] <= 0 and r.cv > 0


def test_restricao_estatica_nao_simula(base, lengths, sc, tmp_path):
    fake = FakeMatsim()
    ev = make_ev(base, lengths, sc, tmp_path, runner=fake, r_min=8)
    antes = len(fake.calls)
    y, n = base.encode_baseline()
    y[:2] = 0                                                 # R = 6 < r_min = 8
    r = ev.evaluate(y, n)
    assert r.status == "static_infeasible" and r.g["R_min"] > 0 and not r.measured
    assert r.f[0] == pytest.approx(3.0 * ev.ref["z1"]) and len(fake.calls) == antes


def test_headway_violado_marca_inviavel(base, lengths, sc, tmp_path):
    ev = make_ev(base, lengths, sc, tmp_path)
    y, n = base.encode_baseline()
    n[:, :] = 1                                               # 1 ônibus em tudo: headway estoura
    r = ev.evaluate(y, n)
    assert r.g["headway"] > 0 and r.status == "static_infeasible"


def test_cache_e_dormentes(base, lengths, sc, tmp_path):
    fake = FakeMatsim()
    ev = make_ev(base, lengths, sc, tmp_path, runner=fake)
    y, n = base.encode_baseline()
    y[3] = 0
    a = ev.evaluate(y, n)
    n2 = n.copy()
    n2[3, :] = 1                                              # gene dormente: mesmo fenótipo
    b = ev.evaluate(y, n2)
    assert a.key == b.key and b.status == "cached" and fake.calls.count(a.key) == 1
    assert (tmp_path / "runs" / a.key / "result.json").exists()


def test_cleanup_remove_iters(base, lengths, sc, tmp_path):
    ev = make_ev(base, lengths, sc, tmp_path)
    y, n = base.encode_baseline()
    out = tmp_path / "runs" / ev.key(y, n) / "output"
    assert (out / "fitness.json").exists() and not (out / "ITERS").exists()


def test_evaluate_many_deduplica_e_mantem_ordem(base, lengths, sc, tmp_path):
    fake = FakeMatsim()
    ev = make_ev(base, lengths, sc, tmp_path, runner=fake)
    y, n = base.encode_baseline()
    y1 = y.copy(); y1[0] = 0
    y2 = y.copy(); y2[1] = 0
    pop = [(y1, n), (y2, n), (y1, n.copy()), (y, n)]
    for w in (1, 3):
        res = ev.evaluate_many(pop, workers=w)
        assert [r.key for r in res] == [ev.key(a, b) for a, b in pop]
        assert res[0] is res[2]
    assert fake.calls.count(ev.key(y1, n)) == 1


def test_falha_do_matsim_nao_derruba(base, lengths, sc, tmp_path):
    ev = make_ev(base, lengths, sc, tmp_path)
    ev.runner = FakeMatsim(fail=True)
    y, n = base.encode_baseline()
    y[0] = 0
    r = ev.evaluate(y, n)
    assert r.status == "failed" and not r.feasible and r.cv > 0 and "simulado" in r.error
    assert not (tmp_path / "runs" / r.key / "result.json").exists()           # falha não vai para o cache


def test_falhas_demais_param_tudo(base, lengths, sc, tmp_path):
    ev = make_ev(base, lengths, sc, tmp_path, max_consecutive_failures=2)
    ev.runner = FakeMatsim(fail=True)
    y, n = base.encode_baseline()
    ys = []
    for i in range(3):
        yy = y.copy(); yy[i] = 0; ys.append(yy)
    ev.evaluate(ys[0], n)
    with pytest.raises(EvaluationError, match="falhas seguidas"):
        ev.evaluate(ys[1], n)


def test_evaluate_exige_calibrate(base, lengths, sc, tmp_path):
    (tmp_path / "config.xml").write_text(TEMPLATE)
    (tmp_path / "plans.xml").write_text("<population/>")
    ev = Evaluator(base, lengths, tmp_path / "config.xml", sc / "network.xml.gz", tmp_path / "plans.xml",
                   runs_dir=tmp_path / "r", runner=FakeMatsim())
    with pytest.raises(EvaluationError, match="calibrate"):
        ev.evaluate(*base.encode_baseline())


def test_vetor_para_pymoo(base, lengths, sc, tmp_path):
    from individual import Individual
    ev = make_ev(base, lengths, sc, tmp_path)
    y, n = base.encode_baseline()
    F, G = ev.evaluate_vector(Individual(y, n).to_vector())
    assert len(F) == 2 and len(G) == len(E.G_KEYS) and max(G) <= 0


def test_dataset_jsonl(base, lengths, sc, tmp_path):
    ev = make_ev(base, lengths, sc, tmp_path)
    linhas = (tmp_path / "runs" / "dataset.jsonl").read_text().splitlines()
    d = json.loads(linhas[0])
    assert set(d) == {"key", "seed", "y", "n_eff", "z2_km", "sim"} and len(linhas) == 1


# ------------------------------------------------------------------ leitura das saídas
def test_schema_1_recusado_a_menos_que_legado(tmp_path):
    f = {"objectives": {"avg_wait_time": 5.0, "vehicle_distance": 10.0},
         "constraints": {"avg_score": -100.0, "baseline_score": -100.0, "coverage": 1.0,
                         "max_load_ratio": 0.0, "active_routes": 7, "max_headway": 600.0}}
    (tmp_path / "fitness.json").write_text(json.dumps(f))
    with pytest.raises(EvaluationError, match="schema 1"):
        read_fitness(tmp_path, EvalConfig())
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sim = read_fitness(tmp_path, EvalConfig(allow_legacy=True))
    assert sim["legacy"] and sim["avg_wait"] == 5.0 and len(w) == 1


def test_virgula_decimal_do_java_da_erro_claro(tmp_path):
    (tmp_path / "fitness.json").write_text('{"schema": 2, "objectives": {"avg_wait_time": 12,3456}}')
    with pytest.raises(EvaluationError, match="Locale.ROOT"):
        read_fitness(tmp_path, EvalConfig())


def test_fitness_sem_arquivo_e_falha_do_individuo(tmp_path):
    with pytest.raises(MatsimFailed):
        read_fitness(tmp_path, EvalConfig())


def test_scorestats_separadores_e_cabecalho(tmp_path):
    casos = {"ponto_e_virgula": ("iteration;avg_executed;avg_worst\n0;1,5;0\n1;-3,25;0\n", -3.25),
             "virgula": ("iteration,avg_executed,avg_worst\n0,1.5,0\n1,-3.25,0\n", -3.25),
             "tab": ("ITERATION\tavg. EXECUTED\tavg. WORST\n0\t2.0\t0\n1\t7.5\t0\n", 7.5),
             "coluna_fora_do_lugar": ("iteration;avg_worst;avg_executed\n0;0;1\n1;0;9.5\n", 9.5)}
    for nome, (txt, esperado) in casos.items():
        d = tmp_path / nome
        d.mkdir()
        (d / "scorestats.csv").write_text(txt)
        assert read_score_stats(d) == esperado, nome
    assert read_score_stats(tmp_path / "nada") is None


def test_score_vem_do_scorestats_nao_do_json(base, lengths, sc, tmp_path):
    ev = make_ev(base, lengths, sc, tmp_path, runner=FakeMatsim(score_in_stats=-42.0))
    assert ev.ref["score"] == -42.0                           # o json diz score+999; o csv manda


def test_stm_sem_dados_e_erro_sistematico(tmp_path):
    (tmp_path / "matsim.log").write_text("[STM_INFO] seed: n_routes=0 paradas, loading=0 paradas\n")
    with pytest.raises(EvaluationError, match="stmInfoDir"):
        check_stm_log(tmp_path / "matsim.log")
    (tmp_path / "ok.log").write_text("[STM_INFO] seed: n_routes=5 paradas, loading=7 paradas\n")
    check_stm_log(tmp_path / "ok.log")


# ------------------------------------------------------------------ config e comando
def test_write_config_extra_e_dir_relativo(tmp_path):
    (tmp_path / "config.xml").write_text(TEMPLATE)
    run = tmp_path / "run"
    run.mkdir()
    out = write_config(tmp_path / "config.xml", run, "n", "p", extra={("STM", "alpha"): "2.0", ("NOVO", "x"): "1"})
    t = etree.parse(str(out))
    val = lambda m, p: t.find(f"./module[@name='{m}']/param[@name='{p}']").get("value")      # noqa: E731
    assert val("STM", "stmInfoDir") == str((tmp_path / "stm_info").resolve())       # *Dir relativo -> absoluto
    assert val("STM", "alpha") == "2.0" and val("NOVO", "x") == "1"


def test_build_command(tmp_path):
    cfg = EvalConfig(classpath=["a.jar", "b.jar"], jvm_args=("-Xmx2g",))
    cmd = build_command(cfg, tmp_path / "config.xml")
    assert cmd[:2] == ["java", "-Xmx2g"] and cmd[cmd.index("--config") + 1].endswith("config.xml")
    assert cmd[cmd.index("-cp") + 1] == "a.jar" + os.pathsep + "b.jar"
    with pytest.raises(EvaluationError, match="classpath"):
        build_command(EvalConfig(), "c.xml")


def test_tag_muda_com_config_do_matsim(base, lengths, sc, tmp_path):
    (tmp_path / "a").mkdir()
    a = make_ev(base, lengths, sc, tmp_path / "a")
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "config.xml").write_text(TEMPLATE.replace('value="10"', 'value="3"'))
    (tmp_path / "b" / "plans.xml").write_text("<population/>")
    b = Evaluator(base, lengths, tmp_path / "b" / "config.xml", sc / "network.xml.gz", tmp_path / "b" / "plans.xml",
                  runs_dir=tmp_path / "rb", runner=FakeMatsim())
    assert a.tag != b.tag                                     # outro config -> outro cache


# ------------------------------------------------------------------ arquivo REAL do Java antigo
def test_fitness_real_do_java_antigo(tmp_path):
    """fitness.json que o Java atual gerou (pt-BR): vírgula decimal, sem schema, baseline_score fixo."""
    shutil.copy(HERE / "data" / "fitness_ptBR_legacy.json", tmp_path / "fitness.json")
    with pytest.raises(EvaluationError, match="Locale.ROOT"):
        read_fitness(tmp_path, EvalConfig())                      # padrão: recusa (e diz como corrigir)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        sim = read_fitness(tmp_path, EvalConfig(allow_legacy=True))
    assert sim["schema"] == 1 and sim["legacy"]
    assert sim["avg_wait"] == 1.1974 and sim["vehicle_km_java"] == 7803.6086
    assert sim["avg_score_java"] == -59.3502 and sim["active_routes_java"] == 7


# ------------------------------------------------------------------ script de execução
def test_run_baseline_ponta_a_ponta(sc, tmp_path):
    spec = importlib.util.spec_from_file_location("run_baseline", HERE.parent / "tools" / "run_baseline.py")
    rb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rb)
    scen = tmp_path / "scenario"
    shutil.copytree(sc, scen)
    (scen / "config.xml").write_text(TEMPLATE)
    (scen / "plans.xml").write_text("<population/>")
    fake = FakeMatsim()
    args = rb.parse(["--scenario", str(scen), "--runs", str(tmp_path / "runs"), "--classpath", "x.jar",
                     "--seeds", "7", "8", "--demo"])
    out = rb.run(args, runner=fake)
    assert (scen / "link_lengths.csv").exists()                   # gerado na 1ª vez
    assert out["baseline"].feasible and out["baseline"].status == "cached" and out["baseline"].seed == 7
    assert len(out) == 4 and all(r.status in ("ok", "static_infeasible") for k, r in out.items() if k not in ("ref", "baseline"))
    assert len(set(fake.calls)) == len(fake.calls) >= 2           # 2 sementes da baseline + vizinhos, sem repetir


# ------------------------------------------------------------------ modo "events" (sem depender do Java novo)
def test_modo_eventos_igual_ao_fitness_json(base, lengths, sc, tmp_path):
    for d in ("a", "b"):
        (tmp_path / d).mkdir()
    ev_f = make_ev(base, lengths, sc, tmp_path / "a")
    ev_e = make_ev(base, lengths, sc, tmp_path / "b", metrics_source="events")
    assert ev_e.ref["z1"] == pytest.approx(ev_f.ref["z1"], rel=1e-6)
    assert ev_e.ref["pt_users"] == ev_f.ref["pt_users"] == 100      # motorista e os 5 que nunca embarcam ficam de fora
    assert ev_e.n_agents == 100
    y, n = base.encode_baseline()
    y[0] = 0
    ra, rb = ev_f.evaluate(y, n), ev_e.evaluate(y, n)
    assert ra.g["coverage"] == pytest.approx(rb.g["coverage"]) and ra.g["score"] == pytest.approx(rb.g["score"])
    assert ra.f[0] == pytest.approx(rb.f[0], rel=1e-6) and ra.f[1] == rb.f[1]


def test_modo_eventos_nao_precisa_de_fitness_json(base, lengths, sc, tmp_path):
    ev = make_ev(base, lengths, sc, tmp_path, runner=FakeMatsim(fitness=False), metrics_source="events")
    r = ev.evaluate(*base.encode_baseline())
    assert r.feasible and r.measured and "z2_gap_km" not in r.metrics


def test_modo_eventos_usa_fitness_json_antigo_so_para_conferir_z2(base, lengths, sc, tmp_path):
    legado = (HERE / "data" / "fitness_ptBR_legacy.json").read_text()          # vírgula decimal, schema 1
    ev = make_ev(base, lengths, sc, tmp_path, runner=FakeMatsim(fitness_text=legado), metrics_source="events")
    r = ev.evaluate(*base.encode_baseline())
    assert r.metrics["z2_km_java"] == 7803.6086 and r.metrics["z2_gap_km"] == pytest.approx(r.f[1] - 7803.6086)
    assert r.feasible                                       # o schema 1 não atrapalha: nada dele vira Z1/cobertura


def test_sem_arquivo_de_eventos_erro_claro(base, lengths, sc, tmp_path):
    with pytest.raises(EvaluationError, match="eventos"):
        make_ev(base, lengths, sc, tmp_path, runner=FakeMatsim(events=False), metrics_source="events")


def test_find_events_prefere_a_maior_iteracao_numerica(tmp_path):
    for it in (2, 10):
        d = tmp_path / "ITERS" / f"it.{it}"
        d.mkdir(parents=True)
        (d / f"{it}.events.xml.gz").write_bytes(b"")
    assert E.find_events(tmp_path).name == "10.events.xml.gz"           # 10 > 2 (não é ordem alfabética)
    (tmp_path / "output_events.xml.gz").write_bytes(b"")
    assert E.find_events(tmp_path).name == "output_events.xml.gz"        # o arquivo final tem prioridade


def test_count_agents_xml_e_gz(tmp_path):
    (tmp_path / "p.xml").write_text(PLANS_100)
    with gzip.open(tmp_path / "p.xml.gz", "wt") as f:
        f.write(PLANS_100)
    assert E.count_agents(tmp_path / "p.xml") == E.count_agents(tmp_path / "p.xml.gz") == 100


def test_config_ao_lado_do_template(base, lengths, sc, tmp_path):
    """Por padrão o config vai para run_dir (não vaza .eval_* em scenario/); com
    config_beside_template=True roda na pasta do template e remove o temporário ao fim."""
    fake = FakeMatsim()
    ev = make_ev(base, lengths, sc, tmp_path, runner=fake, metrics_source="events", config_beside_template=True)
    path, params = fake.cfgs[0]
    assert path.parent == tmp_path and path.name.startswith(".eval_")
    assert params["writeEventsInterval"] == "10"                         # lastIteration do template
    assert not list(tmp_path.glob(".eval_*")) and (tmp_path / "runs" / fake.calls[0] / "config.xml").exists()
    fake2 = FakeMatsim()
    (tmp_path / "x").mkdir()
    make_ev(base, lengths, sc, tmp_path / "x", runner=fake2, metrics_source="events", last_iteration=3)
    path2, params2 = fake2.cfgs[0]
    assert path2.parent.name == fake2.calls[0] and params2["writeEventsInterval"] == "3"
