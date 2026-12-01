"""Testes do decodificador, contra o schedule REAL em scenario/.

Ideia geral: sem rodar o MATSim, verificamos PROPRIEDADES que o resultado do
decodificador precisa ter. Rodar: python -m pytest tests -q
"""
import collections
import sys
from pathlib import Path

import numpy as np
import pytest
from lxml import etree

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from decoder import Baseline, decode, plan, run_time, to_s, PARSER, VEH_NS

SC = Path(__file__).parent.parent / "scenario"


@pytest.fixture(scope="module")
def base():
    """Lê o schedule real uma única vez e reaproveita nos testes (é a parte lenta)."""
    return Baseline(SC / "schedule.xml", SC / "vehicles.xml")


def load(out):
    """Relê os XML gerados: devolve (raiz do schedule, {veículo: tipo})."""
    s = etree.parse(str(Path(out) / "transitSchedule.xml"), PARSER).getroot()
    v = etree.parse(str(Path(out) / "transitVehicles.xml"), PARSER).getroot()
    return s, {x.get("id"): x.get("type") for x in v.iter(f"{{{VEH_NS}}}vehicle")}


def test_integridade_referencial(base, tmp_path):
    """O XML é coerente: paradas existem, offsets crescem, veículos e ids de partida válidos/únicos.
    Se isto falhar o MATSim nem consegue ler o schedule."""
    y, n = base.encode_baseline()
    decode(base, y, n, tmp_path)
    s, veh = load(tmp_path)
    stops = {x.get("id") for x in s.iter("stopFacility")}
    ids = set()
    for rt in s.iter("transitRoute"):
        assert all(p.get("refId") in stops for p in rt.find("routeProfile"))
        offs = [to_s(p.get("arrivalOffset")) for p in rt.find("routeProfile")]
        assert offs == sorted(offs)
        for d in rt.find("departures"):
            assert d.get("vehicleRefId") in veh
            assert d.get("id") not in ids
            ids.add(d.get("id"))


def test_contagem_viagens_baseline(base):
    """Com n = n_base o decodificador reproduz o número de viagens real por
    (linha, sentido, faixa), com tolerância pelo arredondamento da média I/V."""
    y, n = base.encode_baseline()
    deps, _ = plan(base, y, n)
    real = collections.Counter((base.li[t.line], t.dir, base.band_of(t.dep)) for t in base.trips)
    dec = collections.Counter((d["l"], d["dir"], d["h"]) for d in deps)
    for k, r in real.items():
        assert abs(dec[k] - r) <= max(3, 0.1 * r), (k, r, dec[k])


def test_veiculos_por_faixa_igual_a_n(base):
    """Em cada (linha, faixa) a frota usada não passa de n ônibus (n é a frota de verdade)."""
    y, n = base.encode_baseline()
    deps, _ = plan(base, y, n)
    for l in range(base.L):
        for h in range(base.H):
            if base.mask[l, h]:
                assert len({d["veh"] for d in deps if d["l"] == l and d["h"] == h}) <= n[l, h]


def test_linha_desativada_some(base, tmp_path):
    """y[l] = 0 -> a linha não aparece no schedule gerado."""
    y, n = base.encode_baseline()
    y[3] = 0
    decode(base, y, n, tmp_path)
    s, _ = load(tmp_path)
    assert base.lines[3] not in {l.get("id") for l in s.iter("transitLine")}


def test_dormentes_nao_mudam_fenotipo(base):
    """Com a linha 2 desativada, mudar seus n não altera nenhuma partida (genes dormentes)."""
    y, n = base.encode_baseline()
    y[2] = 0
    n2 = n.copy()
    n2[2, :] = 3
    a, _ = plan(base, y, n)
    b, _ = plan(base, y, n2)
    assert a == b


def test_frequencia_proporcional_a_n(base):
    """Metade dos ônibus -> aproximadamente metade das partidas (frequência ∝ n)."""
    y, n = base.encode_baseline()
    # (linha, faixa) com serviço, ao menos 2 ônibus e muitas viagens (o arredondamento pesa menos)
    cand = [(l, h) for l in range(base.L) for h in range(base.H) if base.mask[l, h] and n[l, h] >= 2]
    l, h = max(cand, key=lambda k: base.c0[k])
    n2 = n.copy()
    n2[l, h] = max(1, n[l, h] // 2)
    d1, _ = plan(base, y, n)
    d2, _ = plan(base, y, n2)
    c1 = sum(1 for d in d1 if d["l"] == l and d["h"] == h)
    c2 = sum(1 for d in d2 if d["l"] == l and d["h"] == h)
    assert abs(c2 / c1 - n2[l, h] / n[l, h]) < 0.1


def test_sem_sobreposicao_do_mesmo_veiculo(base):
    """Um ônibus só começa uma viagem depois de terminar a anterior (cadeia ida/volta válida)."""
    y, n = base.encode_baseline()
    deps, _ = plan(base, y, n)
    byv = collections.defaultdict(list)
    for d in deps:
        byv[d["veh"]].append(d)
    for v, ds in byv.items():
        ds.sort(key=lambda z: z["dep"])
        for a, b in zip(ds, ds[1:]):
            rt = run_time(base, a["l"], a["dir"], a["h"])      # com o mesmo fallback do plan
            assert b["dep"] >= a["dep"] + rt - 1, v


def test_determinismo(base, tmp_path):
    """Mesmo indivíduo -> arquivos byte a byte idênticos (necessário para o cache valer)."""
    y, n = base.encode_baseline()
    decode(base, y, n, tmp_path / "a")
    decode(base, y, n, tmp_path / "b")
    assert (tmp_path / "a/transitSchedule.xml").read_bytes() == (tmp_path / "b/transitSchedule.xml").read_bytes()
