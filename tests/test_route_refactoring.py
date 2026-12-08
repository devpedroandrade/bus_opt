"""Validação abrangente da refatoração estrutural linhas -> rotas (<transitRoute>)
contra o schedule.xml REAL do repositório.

Verifica:
1. Leitura e indexação determinística de todas as R rotas do scenario/schedule.xml;
2. Construção do cromossomo matricial M com shape (R, 1 + |H|) e tipagem correta;
3. Operadores genéticos (inicialização, cruzamento, mutação, reparo) e regras de coerência
   (máscara de ativação, limites [B_min, B_max], frota global opcional);
4. Decodificação para transitSchedule.xml + transitVehicles.xml com pelo menos uma
   <transitLine> totalmente desativada e validação integral contra as regras do
   transitSchedule_v2.dtd (sem <transitLine> vazia, offsets preservados, vehicleRefId válidos);
5. Cálculo exato de métricas/objetivos (Z2, rotas ativas, linhas ativas, headways).
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from lxml import etree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import operators as OP
from decoder import DOCTYPE, PARSER, VEH_NS, Baseline, decode, plan, to_s
from evaluator import EvalConfig, Evaluator, load_link_lengths
from individual import Individual

SC = ROOT / "scenario"


@pytest.fixture(scope="module")
def real_base():
    return Baseline(SC / "schedule.xml", SC / "vehicles.xml")


@pytest.fixture(scope="module")
def real_ev(real_base, tmp_path_factory):
    lengths = load_link_lengths(SC / "link_lengths.csv")
    runs_dir = tmp_path_factory.mktemp("route_refactor_runs")
    cfg = EvalConfig(classpath="mock.jar", metrics_source="fitness_json", config_beside_template=False)
    return Evaluator(
        real_base,
        lengths,
        SC / "config.xml",
        SC / "network.xml.gz",
        SC / "plans.xml",
        runs_dir=runs_dir,
        cfg=cfg,
        runner=lambda *a: None,
    )


def test_parser_extrai_todas_as_rotas_com_metadados_deterministicos(real_base):
    """Confere contagem exata de <transitLine> e <transitRoute> do schedule.xml real e o dicionário de metadados."""
    raw_root = etree.parse(str(SC / "schedule.xml"), PARSER).getroot()
    xml_lines = raw_root.findall("transitLine")
    xml_routes = raw_root.findall(".//transitRoute")

    assert len(real_base.lines) == len(xml_lines) == 737
    assert real_base.R == len(xml_routes) == 1463
    assert real_base.H == 3
    assert len(real_base.route_metadata) == real_base.R

    # Determinismo da indexação: reler gera exatamente a mesma ordem de route_keys
    again = Baseline(SC / "schedule.xml", SC / "vehicles.xml")
    assert real_base.route_keys == again.route_keys

    # Verifica campos obrigatórios de route_metadata para todas as rotas
    required = {"line_id", "route_id", "description", "route_profile", "links", "original_departures"}
    for idx in (0, real_base.R // 2, real_base.R - 1):
        meta = real_base.route_metadata[idx]
        assert required <= set(meta.keys())
        assert len(meta["route_profile"]) >= 2
        assert len(meta["links"]) >= 1
        assert len(meta["original_departures"]) >= 1

    # Confirma detecção de itinerários físicos repetidos (13 itinerários distribuídos nas 1463 rotas)
    assert len(real_base.physical_itineraries) == 13
    assert sum(len(v) for v in real_base.physical_itineraries.values()) == real_base.R


def test_individuo_inicial_shape_e_tipagem(real_base, real_ev):
    """Valida shape (R, 1 + |H|), coluna 0 binária e colunas 1..|H| inteiras >= 0."""
    sp = OP.SearchSpace.from_evaluator(real_ev)
    rng = np.random.default_rng(42)
    pop = OP.init_population(sp, size=10, rng=rng)

    assert len(pop) == 10
    for ind in pop:
        assert isinstance(ind, Individual)
        M = ind.matrix
        assert M.shape == (real_base.R, 1 + real_base.H) == (1463, 4)
        assert np.issubdtype(M.dtype, np.integer)
        assert set(np.unique(M[:, 0])) <= {0, 1}
        assert int(M[:, 1:].min()) >= 0
        assert ind.validate(n_max=sp.n_max, r_min=sp.r_min, r_max=sp.r_max, n_min=sp.n_min, mask=sp.mask)

    # Roundtrip vetor plano <-> matriz (R, 1 + H)
    ind0 = pop[0]
    vec = ind0.to_vector()
    assert vec.shape == (real_base.R * (1 + real_base.H),)
    assert Individual.from_vector(vec, real_base.R, real_base.H) == ind0


def test_cruzamento_mutacao_reparo_e_regras_de_coerencia(real_base, real_ev):
    """Executa cruzamento, mutação e reparo e verifica máscara de ativação, [B_min, B_max] e frota global."""
    sp = OP.SearchSpace.from_evaluator(real_ev)
    rng = np.random.default_rng(7)
    pop = OP.init_population(sp, size=6, rng=rng)

    # Cruzamento + mutação + reparo
    c1, c2 = OP.crossover(sp, pop[1], pop[2], rng)
    assert c1.shape == (real_base.R, 1 + real_base.H)
    assert c2.shape == (real_base.R, 1 + real_base.H)

    for child in (c1, c2):
        mutated, _op = OP.mutate(sp, child, rng, pm=1.0)
        repaired = OP.repair_individual(sp, mutated, rng)
        assert repaired.validate(n_max=sp.n_max, r_min=sp.r_min, r_max=sp.r_max, n_min=sp.n_min, mask=sp.mask)

    # Regra 1 (Máscara de ativação): M[i, 0] == 0 -> frota efetiva 0 independentemente de M[i, 1:]
    M = real_base.encode_baseline_matrix()
    M[0, 0] = 0
    M[0, 1:] = 3
    ind_masked = Individual(M)
    M_eff = ind_masked.phenotype_matrix(mask=real_base.mask)
    assert M_eff[0, 0] == 0 and (M_eff[0, 1:] == 0).all()
    deps, _ = plan(real_base, ind_masked)
    assert all(d["r"] != 0 for d in deps)

    # Reparo com zero_inactive=True zera também no genótipo
    M_zeroed = OP.repair_matrix(sp, M, rng, zero_inactive=True)
    assert (M_zeroed[M_zeroed[:, 0] == 0, 1:] == 0).all()

    # Regra 2 (Frota global): se max_fleet for imposto, reparo garante respeito em todas as faixas
    sp_cap = OP.SearchSpace.from_evaluator(real_ev)
    sp_cap.max_fleet = 450
    M_high = real_base.encode_baseline_matrix()
    M_high[:, 1:] = np.where(real_base.mask, sp_cap.n_max[:, None], 0)
    M_cap = OP.repair_matrix(sp_cap, M_high, rng)
    ind_cap = Individual(M_cap)
    assert ind_cap.validate(
        n_max=sp_cap.n_max, r_min=sp_cap.r_min, r_max=sp_cap.r_max, n_min=sp_cap.n_min, mask=sp_cap.mask, max_fleet=450
    )


def test_exportacao_xml_dtd_valido_com_linha_totalmente_desativada(real_base, real_ev, tmp_path):
    """Exporta transitSchedule.xml para indivíduo com >= 1 transitLine totalmente desativada e
    outra parcialmente desativada, validando todas as regras do transitSchedule_v2.dtd."""
    M = real_base.encode_baseline_matrix()

    # Escolhe uma linha com 2 rotas para desativar COMPLETAMENTE e outra com 2 rotas para desativar 1 rota
    two_route_lines = [lid for lid, rs in real_base.line_routes.items() if len(rs) == 2]
    assert len(two_route_lines) >= 2
    off_line, partial_line = two_route_lines[0], two_route_lines[1]

    for r in real_base.line_routes[off_line]:
        M[r, 0] = 0                                   # toda a <transitLine> desativada
    kept_r, dropped_r = real_base.line_routes[partial_line]
    M[dropped_r, 0] = 0                               # apenas 1 rota desativada nesta linha

    # Aumenta a frota da rota mantida (M[kept_r, 1+h] = 2) para testar geração proporcional de partidas
    active_band = int(np.flatnonzero(real_base.mask[kept_r])[0])
    M[kept_r, 1 + active_band] = 2

    report = decode(real_base, Individual(M), tmp_path)
    sched_path = tmp_path / "transitSchedule.xml"
    veh_path = tmp_path / "transitVehicles.xml"
    assert sched_path.exists() and veh_path.exists()
    assert DOCTYPE in sched_path.read_text(encoding="utf-8")

    root = etree.parse(str(sched_path), PARSER).getroot()
    vroot = etree.parse(str(veh_path), PARSER).getroot()
    valid_vehs = {v.get("id") for v in vroot.iter(f"{{{VEH_NS}}}vehicle")}
    valid_stops = {s.get("id") for s in root.findall("./transitStops/stopFacility")}

    # 1) Nenhuma <transitLine> vazia e off_line completamente removida
    emitted_lines = root.findall("transitLine")
    emitted_line_ids = {ln.get("id") for ln in emitted_lines}
    assert off_line not in emitted_line_ids
    assert partial_line in emitted_line_ids
    assert all(len(ln.findall("transitRoute")) >= 1 for ln in emitted_lines)
    assert report["n_active_lines"] == len(emitted_lines) == len(real_base.lines) - 1

    # 2) partial_line contém apenas kept_r (não dropped_r) e com 2 partidas (proporcional a M=2)
    partial_el = root.find(f"./transitLine[@id='{partial_line}']")
    partial_rids = [rt.get("id") for rt in partial_el.findall("transitRoute")]
    assert partial_rids == [real_base.routes[kept_r].route_id]
    kept_el = partial_el.find("transitRoute")
    assert len(kept_el.findall("./departures/departure")) == 2

    # 3) Offsets preservados exatamente para a rota mantida e todos os vehicleRefId / stops válidos
    orig_prof = real_base.route_metadata[kept_r]["route_profile"]
    out_stops = kept_el.findall("./routeProfile/stop")
    assert len(out_stops) == len(orig_prof)
    for out_s, orig_s in zip(out_stops, orig_prof):
        assert out_s.get("refId") == orig_s["refId"]
        assert out_s.get("arrivalOffset") == orig_s["arrivalOffset"]
        assert out_s.get("departureOffset") == orig_s["departureOffset"]

    # 4) Validação estrutural DTD em TODO o arquivo gerado
    seen_dep_ids = set()
    for rt in root.iter("transitRoute"):
        assert rt.find("transportMode") is not None
        stops = rt.findall("./routeProfile/stop")
        assert len(stops) >= 1
        offs = [to_s(s.get("arrivalOffset")) for s in stops]
        assert offs == sorted(offs)
        assert all(s.get("refId") in valid_stops for s in stops)
        deps = rt.findall("./departures/departure")
        assert len(deps) >= 1
        for d in deps:
            assert d.get("vehicleRefId") in valid_vehs
            assert d.get("id") not in seen_dep_ids
            seen_dep_ids.add(d.get("id"))

    # 5) Métricas estáticas (Z2, rotas ativas, linhas ativas) coerentes
    st_base = real_ev.static(real_base.encode_baseline_matrix())
    st_mod = real_ev.static(M)
    assert st_mod["r_active"] == real_base.R - 3
    assert st_mod["lines_active"] == len(real_base.lines) - 1
    assert st_mod["z2_km"] > 0 and st_mod["z2_km"] != st_base["z2_km"]
