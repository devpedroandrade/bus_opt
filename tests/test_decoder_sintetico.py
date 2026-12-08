"""Casos de borda do decodificador em nível de rotas, com cenário SINTÉTICO (tests/make_scenario.py)."""
import collections
import sys
from pathlib import Path

import pytest
from lxml import etree

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
from decoder import Baseline, Config, decode, plan, to_s, PARSER
from make_scenario import build


@pytest.fixture(scope="module")
def sc(tmp_path_factory):
    return build(tmp_path_factory.mktemp("sintetico"))


@pytest.fixture(scope="module")
def base(sc):
    return Baseline(sc / "schedule.xml", sc / "vehicles.xml")


def test_rota_sem_servico_na_faixa(base):
    """Rota 0400_V não tem partidas entre 9h e 16h (mask False): não gera partidas nessa faixa."""
    r_v = base.ri[("line_0400", "0400_V")]
    r_i = base.ri[("line_0400", "0400_I")]
    assert not base.mask[r_v, 1]
    assert base.mask[r_i, 1]
    y, n = base.encode_baseline()
    deps, warn = plan(base, y, n)
    dec_v = sum(1 for d in deps if d["r"] == r_v and d["h"] == 1)
    dec_i = sum(1 for d in deps if d["r"] == r_i and d["h"] == 1)
    assert dec_v == 0
    assert dec_i == base.c0[r_i, 1]
    assert not [w for w in warn if w[0] == "0400_I" and w[1] == 1]


def test_offsets_opcionais(base, tmp_path):
    """O schedule sintético não tem arrivalOffset na 1ª parada nem departureOffset na última.
    A leitura aceita e o XML decodificado traz os dois em todas, preservando a ordem."""
    y, n = base.encode_baseline()
    decode(base, y, n, tmp_path)
    root = etree.parse(str(tmp_path / "transitSchedule.xml"), PARSER).getroot()
    for rt in root.iter("transitRoute"):
        for s in rt.find("routeProfile"):
            assert to_s(s.get("arrivalOffset")) <= to_s(s.get("departureOffset"))


def test_offsets_ausentes_nos_dois_atributos(sc, tmp_path):
    """Parada sem arrivalOffset E sem departureOffset é schedule inválido: erro claro."""
    txt = (sc / "schedule.xml").read_text()
    i = txt.index("<stop ")
    j = txt.index("/>", i)
    (tmp_path / "schedule.xml").write_text(txt[:i] + '<stop refId="s0" awaitDeparture="true"' + txt[j:])
    with pytest.raises(ValueError, match="sem arrivalOffset nem departureOffset"):
        Baseline(tmp_path / "schedule.xml", sc / "vehicles.xml")


def test_janela_comeca_na_primeira_partida_real_da_rota(base):
    """A 1ª partida decodificada de cada (rota, faixa) coincide com a 1ª partida real."""
    y, n = base.encode_baseline()
    deps, _ = plan(base, y, n)
    for (r, h), ds in base.route_band_deps.items():
        dec0 = min(x["dep"] for x in deps if x["r"] == r and x["h"] == h)
        real0 = min(d["departure_s"] for d in ds)
        assert abs(dec0 - real0) < 1, (r, h)


def test_linha_vazia_removida_e_parcial_mantida(base, tmp_path):
    """Desativar 1 rota de line_0400 mantém a linha com a outra rota; desativar ambas remove a linha."""
    y, n = base.encode_baseline()
    r_i = base.ri[("line_0400", "0400_I")]
    r_v = base.ri[("line_0400", "0400_V")]

    y_half = y.copy()
    y_half[r_v] = 0
    decode(base, y_half, n, tmp_path / "half")
    root_half = etree.parse(str(tmp_path / "half" / "transitSchedule.xml"), PARSER).getroot()
    ln_half = root_half.find("./transitLine[@id='line_0400']")
    assert ln_half is not None
    assert [rt.get("id") for rt in ln_half.findall("transitRoute")] == ["0400_I"]

    y_none = y.copy()
    y_none[r_i] = 0
    y_none[r_v] = 0
    decode(base, y_none, n, tmp_path / "none")
    root_none = etree.parse(str(tmp_path / "none" / "transitSchedule.xml"), PARSER).getroot()
    assert root_none.find("./transitLine[@id='line_0400']") is None


def test_baseline_sem_ciclos_inviaveis(base):
    """Em dados regulares o ciclo calibrado cobre o tempo de percurso da rota."""
    y, n = base.encode_baseline()
    assert plan(base, y, n)[1] == []


def test_fingerprint(sc, base):
    """Mesmos arquivos + mesma Config -> mesmo fingerprint; Config diferente -> outro."""
    again = Baseline(sc / "schedule.xml", sc / "vehicles.xml")
    other = Baseline(sc / "schedule.xml", sc / "vehicles.xml", Config(nmax_factor=2.0))
    assert again.fingerprint == base.fingerprint
    assert other.fingerprint != base.fingerprint
    y, n = base.encode_baseline()
    assert base.key(y, n, 1) != other.key(y, n, 1)
