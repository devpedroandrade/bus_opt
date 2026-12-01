"""Casos de borda do decodificador, com um cenário SINTÉTICO (tests/make_scenario.py).

Independem de scenario/: cada teste constrói os dados de que precisa.
Rodar: python -m pytest tests -q
"""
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


def test_sentido_ausente_na_faixa(base):
    """Linha 0400 não tem viagens V entre 9h e 16h: o decodificador não pode inventá-las
    nem diluir as viagens reais do sentido I (antes: 35 reais viravam 18 e surgiam 18 em V)."""
    l, h = base.li["line_0400"], 1
    assert base.dirs_h[(l, h)] == ["I"]
    y, n = base.encode_baseline()
    deps, warn = plan(base, y, n)
    dec = collections.Counter(d["dir"] for d in deps if d["l"] == l and d["h"] == h)
    real_i = len(base.groups[(l, "I", h)])
    assert dec.get("V", 0) == 0
    assert abs(dec["I"] - real_i) <= max(3, 0.1 * real_i)
    assert not [w for w in warn if w[0] == "line_0400" and w[1] == h]


def test_offsets_opcionais(base, tmp_path):
    """O schedule sintético (como o do MATSim) não tem arrivalOffset na 1ª parada nem
    departureOffset na última. A leitura aceita e o XML decodificado traz os dois em todas."""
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


def test_janela_comeca_no_primeiro_sentido(base):
    """A 1ª partida decodificada do 1º sentido cai na 1ª partida REAL desse sentido na faixa
    (antes a janela vinha do sentido com mais viagens e a fase do serviço se deslocava)."""
    y, n = base.encode_baseline()
    deps, _ = plan(base, y, n)
    for (l, h), dirs in base.dirs_h.items():
        d0 = dirs[0]
        dec0 = min(x["dep"] for x in deps if x["l"] == l and x["h"] == h and x["dir"] == d0)
        real0 = min(t.dep for t in base.groups[(l, d0, h)])
        assert abs(dec0 - real0) < 1, (l, h)


def test_baseline_sem_ciclos_inviaveis(base):
    """Em dados regulares o ciclo calibrado cobre ida + volta (nenhum aviso do plan)."""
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
