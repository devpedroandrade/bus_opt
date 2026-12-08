"""Testes do decodificador em nível de rotas (<transitRoute>), contra o schedule REAL em scenario/."""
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
    """Lê o schedule real uma única vez e reaproveita nos testes."""
    return Baseline(SC / "schedule.xml", SC / "vehicles.xml")


def load(out):
    """Relê os XML gerados: devolve (raiz do schedule, {veículo: tipo})."""
    s = etree.parse(str(Path(out) / "transitSchedule.xml"), PARSER).getroot()
    v = etree.parse(str(Path(out) / "transitVehicles.xml"), PARSER).getroot()
    return s, {x.get("id"): x.get("type") for x in v.iter(f"{{{VEH_NS}}}vehicle")}


def test_integridade_referencial(base, tmp_path):
    """O XML é coerente: paradas existem, offsets crescem, veículos e ids de partida válidos/únicos."""
    M = base.encode_baseline_matrix()
    assert M.shape == (base.R, 1 + base.H)
    decode(base, M, tmp_path)
    s, veh = load(tmp_path)
    stops = {x.get("id") for x in s.iter("stopFacility")}
    ids = set()
    for ln in s.findall("transitLine"):
        assert len(ln.findall("transitRoute")) >= 1
    for rt in s.iter("transitRoute"):
        assert all(p.get("refId") in stops for p in rt.find("routeProfile"))
        offs = [to_s(p.get("arrivalOffset")) for p in rt.find("routeProfile")]
        assert offs == sorted(offs)
        deps = rt.find("departures").findall("departure")
        assert len(deps) >= 1
        for d in deps:
            assert d.get("vehicleRefId") in veh
            assert d.get("id") not in ids
            ids.add(d.get("id"))


def test_contagem_viagens_baseline(base):
    """Com n = n_base o decodificador reproduz o número de partidas real por (rota, faixa)."""
    y, n = base.encode_baseline()
    deps, _ = plan(base, y, n)
    dec = collections.Counter((d["r"], d["h"]) for d in deps)
    for r in range(base.R):
        for h in range(base.H):
            if base.mask[r, h]:
                assert dec[(r, h)] == base.c0[r, h]
            else:
                assert dec[(r, h)] == 0


def test_veiculos_por_faixa_igual_a_n(base):
    """Em cada (rota, faixa) a frota usada não passa de n ônibus."""
    y, n = base.encode_baseline()
    deps, _ = plan(base, y, n)
    by_rh = collections.defaultdict(set)
    for d in deps:
        by_rh[(d["r"], d["h"])].add(d["veh"])
    for r in range(base.R):
        for h in range(base.H):
            if base.mask[r, h]:
                assert len(by_rh[(r, h)]) <= n[r, h]


def test_rota_e_linha_desativadas_somem(base, tmp_path):
    """y[r] = 0 omite o <transitRoute>; desativar todas as rotas de um <transitLine> remove o pai."""
    y, n = base.encode_baseline()
    lid = base.lines[0]
    child_rs = base.line_routes[lid]
    for r in child_rs:
        y[r] = 0
    decode(base, y, n, tmp_path)
    s, _ = load(tmp_path)
    assert lid not in {ln.get("id") for ln in s.findall("transitLine")}
    emitted_rids = {rt.get("id") for rt in s.iter("transitRoute")}
    for r in child_rs:
        assert base.routes[r].route_id not in emitted_rids


def test_dormentes_nao_mudam_fenotipo(base):
    """Com a rota 2 desativada, mudar seus n não altera nenhuma partida (máscara de ativação)."""
    y, n = base.encode_baseline()
    y[2] = 0
    n2 = n.copy()
    n2[2, :] = 3
    a, _ = plan(base, y, n)
    b, _ = plan(base, y, n2)
    assert a == b


def test_frequencia_proporcional_a_n(base):
    """Dobrar a frota de uma rota ativa dobra aproximadamente suas partidas na faixa."""
    y, n = base.encode_baseline()
    r, h = next((r, h) for r in range(base.R) for h in range(base.H) if base.mask[r, h])
    n2 = n.copy()
    n2[r, h] = min(int(base.n_max[r]), int(n[r, h]) * 2)
    d1, _ = plan(base, y, n)
    d2, _ = plan(base, y, n2)
    c1 = sum(1 for d in d1 if d["r"] == r and d["h"] == h)
    c2 = sum(1 for d in d2 if d["r"] == r and d["h"] == h)
    assert abs(c2 / c1 - n2[r, h] / n[r, h]) < 0.1


def test_sem_sobreposicao_do_mesmo_veiculo(base):
    """Um ônibus só começa uma viagem depois de terminar a anterior."""
    y, n = base.encode_baseline()
    deps, _ = plan(base, y, n)
    byv = collections.defaultdict(list)
    for d in deps:
        byv[d["veh"]].append(d)
    for v, ds in byv.items():
        ds.sort(key=lambda z: z["dep"])
        for a, b in zip(ds, ds[1:]):
            rt = run_time(base, a["r"])
            assert b["dep"] >= a["dep"] + rt - 1, v


def test_determinismo(base, tmp_path):
    """Mesmo indivíduo -> arquivos byte a byte idênticos (necessário para o cache valer)."""
    y, n = base.encode_baseline()
    decode(base, y, n, tmp_path / "a")
    decode(base, y, n, tmp_path / "b")
    assert (tmp_path / "a/transitSchedule.xml").read_bytes() == (tmp_path / "b/transitSchedule.xml").read_bytes()
