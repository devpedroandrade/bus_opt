"""Testes do avaliador (write_config, Z2) e do extrator de comprimentos de links.

Usam o cenário sintético de tests/make_scenario.py. Rodar: python -m pytest tests -q
"""
import importlib.util
import io
import subprocess
import sys
from pathlib import Path

import pytest
from lxml import etree

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
import evaluator
import individual
from decoder import Baseline, plan
from evaluator import fleet_km, load_link_lengths, route_lengths_m, write_config
from make_scenario import build

TOOL = HERE.parent / "tools" / "extract_link_lengths.py"


def run_tool(net, sched, out):
    return subprocess.run([sys.executable, str(TOOL), str(net), str(sched), str(out)],
                          check=True, capture_output=True, text=True)


@pytest.fixture(scope="module")
def sc(tmp_path_factory):
    return build(tmp_path_factory.mktemp("sintetico"))


@pytest.fixture(scope="module")
def base(sc):
    return Baseline(sc / "schedule.xml", sc / "vehicles.xml")


@pytest.fixture(scope="module")
def lengths(sc, tmp_path_factory):
    out = tmp_path_factory.mktemp("ll") / "link_lengths.csv"
    run_tool(sc / "network.xml.gz", sc / "schedule.xml", out)
    return load_link_lengths(out)


# ------------------------------------------------------------------ chave de cache
def test_chave_tem_uma_unica_implementacao():
    assert evaluator.phenotype_key is individual.phenotype_key


def test_chave_do_baseline_usa_mascara_e_cenario(base):
    y, n = base.encode_baseline()
    assert base.key(y, n, 7) == individual.phenotype_key(y, n, 7, base.mask, base.fingerprint)
    assert base.key(y, n, 7) != individual.phenotype_key(y, n, 7)        # o tag do cenário conta


# ------------------------------------------------------------------- write_config
TEMPLATE = """<?xml version="1.0" ?>
<!DOCTYPE config SYSTEM "http://www.matsim.org/files/dtd/config_v2.dtd">
<config>
<module name="transit"><param name="transitScheduleFile" value="x"/><param name="vehiclesFile" value="x"/></module>
<module name="network"><param name="inputNetworkFile" value="net.xml"/></module>
<module name="plans"><param name="inputPlansFile" value="p.xml"/>
  <param name="inputPersonAttributesFile" value="dados/attrs.xml"/></module>
<module name="facilities"><param name="inputFacilitiesFile" value="null"/></module>
<module name="controller"><param name="outputDirectory" value="o"/><param name="lastIteration" value="10"/></module>
<module name="global"><param name="randomSeed" value="1"/><param name="numberOfThreads" value="1"/></module>
</config>"""


def params(path):
    t = etree.parse(str(path))
    return {(m.get("name"), p.get("name")): p.get("value") for m in t.iter("module") for p in m.iter("param")}


def test_write_config(tmp_path):
    tpl_dir = tmp_path / "cenario"
    tpl_dir.mkdir()
    (tpl_dir / "config.xml").write_text(TEMPLATE)
    run = tmp_path / "run"
    run.mkdir()
    out = write_config(tpl_dir / "config.xml", run, "rede.xml.gz", "plans.xml", seed=3,
                       last_iteration=2, threads=2, overwrite_files="deleteDirectoryIfExists")
    p = params(out)
    assert p[("global", "randomSeed")] == "3"
    assert p[("controller", "lastIteration")] == "2" and p[("global", "numberOfThreads")] == "2"
    assert p[("transit", "transitScheduleFile")] == str(run.resolve() / "transitSchedule.xml")
    assert p[("controller", "outputDirectory")] == str(run.resolve() / "output")
    assert p[("controller", "overwriteFiles")] == "deleteDirectoryIfExists"
    # outro arquivo relativo: vira absoluto a partir da pasta do TEMPLATE (não da run_dir)
    assert p[("plans", "inputPersonAttributesFile")] == str((tpl_dir / "dados/attrs.xml").resolve())
    assert p[("facilities", "inputFacilitiesFile")] == "null"           # "null" não é caminho
    assert out.read_text().count("<!DOCTYPE") == 1


def test_write_config_sem_overwrite_por_padrao(tmp_path):
    (tmp_path / "c.xml").write_text(TEMPLATE)
    assert ("controller", "overwriteFiles") not in params(write_config(tmp_path / "c.xml", tmp_path, "n", "p"))


def test_write_config_parametro_ausente(tmp_path):
    (tmp_path / "c.xml").write_text(TEMPLATE.replace('<param name="randomSeed" value="1"/>', ""))
    with pytest.raises(KeyError, match="randomSeed"):
        write_config(tmp_path / "c.xml", tmp_path, "n", "p")


# ------------------------------------------------------------------------------ Z2
def test_fleet_km_bate_com_schedule_real(base, lengths):
    """Baseline decodificado == distância exata do schedule real (mesmo nº de partidas por rota)."""
    y, n = base.encode_baseline()
    deps, _ = plan(base, y, n)
    real_km = sum(len(r.original_departures) * sum(lengths[k] for k in r.links) for r in base.routes) / 1000
    assert fleet_km(base, deps, lengths) == pytest.approx(real_km, rel=1e-6)


def test_fleet_km_desativar_rota_e_route_m_precalculado(base, lengths):
    y, n = base.encode_baseline()
    d_all, _ = plan(base, y, n)
    y2 = y.copy()
    y2[0] = 0
    d_off, _ = plan(base, y2, n)
    route_m = route_lengths_m(base, lengths)
    assert fleet_km(base, d_off, lengths) < fleet_km(base, d_all, lengths)
    assert fleet_km(base, d_all, lengths, route_m) == fleet_km(base, d_all, lengths)


def test_fleet_km_link_ausente(base, lengths):
    """Link faltando numa rota ATIVA -> KeyError listando os links; numa rota desativada, não importa."""
    faltando = base.routes[0].links[0]
    parcial = {k: v for k, v in lengths.items() if k != faltando}
    y, n = base.encode_baseline()
    d_all, _ = plan(base, y, n)
    with pytest.raises(KeyError, match=faltando):
        fleet_km(base, d_all, parcial)
    y2 = y.copy()
    y2[0] = 0
    d_off, _ = plan(base, y2, n)
    assert fleet_km(base, d_off, parcial) > 0


# ------------------------------------------------------------ extract_link_lengths
def test_extrator_ids_nao_numericos(tmp_path):
    """Ids como 'a1'/'pt_2' não podem derrubar a ordenação; numéricos vêm antes, por valor."""
    (tmp_path / "net.xml").write_text(
        '<network><links><link id="10" length="1"/><link id="9" length="2"/><link id="b2" length="3"/>'
        '<link id="a1" length="4"/><link id="fora" length="5"/></links></network>')
    (tmp_path / "s.xml").write_text('<transitSchedule><route><link refId="10"/><link refId="9"/>'
                                    '<link refId="b2"/><link refId="a1"/></route></transitSchedule>')
    run_tool(tmp_path / "net.xml", tmp_path / "s.xml", tmp_path / "o.csv")
    ids = [l.split(",")[0] for l in (tmp_path / "o.csv").read_text().splitlines()[1:]]
    assert ids == ["9", "10", "a1", "b2"]


def test_extrator_libera_memoria():
    """Depois de processar, os <link> vão embora (não ficam milhares de elementos vazios no pai)."""
    spec = importlib.util.spec_from_file_location("extract_link_lengths", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    xml = b"<r>" + b'<link id="1" length="1"/>' * 2000 + b"</r>"
    root = None
    for _, el in etree.iterparse(io.BytesIO(xml), tag="link"):
        mod._free(el)
        root = el.getparent()
    assert len(root) <= 1
