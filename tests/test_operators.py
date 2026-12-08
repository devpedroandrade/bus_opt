"""Testes dos operadores (cruzamento, mutação, reparo, população inicial). Sem MATSim."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
import operators as O
from decoder import Baseline
from evaluator import EvalConfig, Evaluator, load_link_lengths
from individual import Individual
from make_scenario import build

TOOL = HERE.parent / "tools" / "extract_link_lengths.py"
CONFIG = ('<?xml version="1.0" ?><!DOCTYPE config SYSTEM "http://www.matsim.org/files/dtd/config_v2.dtd"><config>'
          '<module name="transit"><param name="transitScheduleFile" value="x"/><param name="vehiclesFile" value="x"/></module>'
          '<module name="network"><param name="inputNetworkFile" value="n"/></module>'
          '<module name="plans"><param name="inputPlansFile" value="p"/></module>'
          '<module name="controller"><param name="outputDirectory" value="o"/><param name="lastIteration" value="10"/></module>'
          '<module name="global"><param name="randomSeed" value="1"/></module></config>')


@pytest.fixture(scope="module")
def ev(tmp_path_factory):
    d = tmp_path_factory.mktemp("op")
    sc = build(d / "sc")
    out = d / "ll.csv"
    subprocess.run([sys.executable, str(TOOL), str(sc / "network.xml.gz"), str(sc / "schedule.xml"), str(out)],
                   check=True, capture_output=True)
    (d / "c.xml").write_text(CONFIG)
    (d / "p.xml").write_text("<population/>")
    base = Baseline(sc / "schedule.xml", sc / "vehicles.xml")
    return Evaluator(base, load_link_lengths(out), d / "c.xml", sc / "network.xml.gz", d / "p.xml",
                     runs_dir=d / "runs", cfg=EvalConfig(metrics_source="fitness_json"), runner=lambda *a: None)


@pytest.fixture(scope="module")
def sp(ev):
    return O.SearchSpace.from_evaluator(ev)


def wild(sp, rng):
    """Genótipo 'selvagem': y aleatório, n uniforme em [1, n_max] (quase sempre inviável)."""
    return (rng.random(sp.L) < 0.5).astype(int), np.array([rng.integers(1, sp.n_max[l] + 1, sp.H) for l in range(sp.L)])


def estatico_ok(ev, y, n):
    return max(ev.static_constraints(ev.static(y, n)).values()) <= 0


# --------------------------------------------------------------------------------- reparo
def test_reparo_deixa_tudo_estaticamente_viavel(ev, sp):
    rng = np.random.default_rng(0)
    sem = com = 0
    for _ in range(200):
        y, n = wild(sp, rng)
        sem += estatico_ok(ev, y, n) if sp.r_min <= y.sum() <= sp.r_max else 0
        y2, n2 = O.repair(sp, y, n, rng)
        com += estatico_ok(ev, y2, n2)
        Individual(y2, n2).validate(n_max=sp.n_max, r_min=sp.r_min, r_max=sp.r_max, n_min=sp.n_min, mask=sp.mask)
    assert com == 200 and sem < 100                 # sem reparo muitos violam; com reparo, nenhum


def test_reparo_nao_mexe_no_que_ja_e_viavel_nem_na_entrada(ev, sp):
    rng = np.random.default_rng(1)
    y, n = sp.y0.copy(), sp.n0.copy()
    y2, n2 = O.repair(sp, y, n, rng)
    assert (y2 == y).all() and (n2 == n).all()
    y3 = np.zeros(sp.L, int)                         # entrada inválida: R = 0 < r_min
    n3 = np.ones((sp.L, sp.H), int)
    O.repair(sp, y3, n3, rng)
    assert y3.sum() == 0 and (n3 == 1).all()         # a entrada não é alterada
    y4, n4 = O.repair(sp, y3, n3, rng)
    assert y4.sum() == sp.r_min and (n4 >= sp.n_min).all()


def test_reparo_reativa_prefere_linhas_movimentadas(ev, sp):
    rng = np.random.default_rng(2)
    cont = np.zeros(sp.L)
    for _ in range(600):
        y, _n = O.repair(sp, np.zeros(sp.L, int), sp.n0, rng)
        cont += y
    ordem_peso = np.argsort(sp.weight)
    assert cont[ordem_peso[-1]] > cont[ordem_peso[0]]


# ----------------------------------------------------------------------------- cruzamento
def test_cruzamento_herda_linhas_inteiras_e_filhos_sao_complementares(sp):
    rng = np.random.default_rng(3)
    a = Individual(np.ones(sp.L, int), np.full((sp.L, sp.H), 2))
    b = Individual(np.zeros(sp.L, int), np.full((sp.L, sp.H), 5))
    viu = set()
    for _ in range(50):
        c1, c2 = O.crossover(sp, a, b, rng)
        for l in range(sp.L):
            da_a1 = (c1.y[l] == a.y[l]) and (c1.n[l] == a.n[l]).all()
            da_b1 = (c1.y[l] == b.y[l]) and (c1.n[l] == b.n[l]).all()
            assert da_a1 != da_b1                                     # linha inteira de UM pai
            assert (c2.y[l] == b.y[l]) == da_a1 and (c2.n[l] == b.n[l]).all() == da_a1   # filho 2 = complemento
        viu.add(tuple(c1.y))
    assert len(viu) > 3                                               # sorteia de verdade


def test_cruzamento_de_pais_iguais_devolve_o_mesmo(sp):
    rng = np.random.default_rng(4)
    a = sp.baseline()
    c1, c2 = O.crossover(sp, a, a.copy(), rng)
    assert c1 == a and c2 == a


# ------------------------------------------------------------------------------- mutação
def estado_meio(sp):
    """Estado onde TODOS os operadores se aplicam: 1 rota desativada, n no meio dos limites."""
    y = np.ones(sp.R, int)
    y[0] = 0
    lo = np.maximum(sp.n_min, 1)
    n = np.where(sp.mask, np.maximum(lo + 1, np.minimum((lo + sp.n_max[:, None]) // 2, sp.n_max[:, None] - 1)), 0)
    return Individual(y, n)


def test_efeito_e_sinal_de_cada_operador(sp):
    rng = np.random.default_rng(5)
    visto = {}
    for _ in range(400):
        ind = estado_meio(sp)
        m, op = O.mutate(sp, ind, rng, pm=1.0)
        visto[op] = visto.get(op, 0) + 1
        if op == "act":
            assert m.y.sum() == ind.y.sum() + 1 and (m.n == ind.n).all()
        elif op == "deact":
            assert m.y.sum() == ind.y.sum() - 1 and (m.n == ind.n).all()      # genes dormentes preservados
        else:
            d = (m.n - ind.n)
            assert (m.y == ind.y).all() and np.count_nonzero(d) == 1
            assert d.sum() == (-1 if op == "inc" else 1)                       # inc headway = MENOS ônibus
            l, h = np.argwhere(d)[0]
            assert ind.y[l] == 1 and sp.mask[l, h]                             # só linha ativa e faixa com serviço
    assert set(visto) == set(O.OPS)


def test_probabilidades_dos_operadores(sp):
    rng = np.random.default_rng(6)
    N, cont = 6000, {op: 0 for op in O.OPS}
    for _ in range(N):
        _, op = O.mutate(sp, estado_meio(sp), rng, pm=1.0)
        cont[op] += 1
    for op, p in zip(O.OPS, O.MUT_PROBS):
        assert abs(cont[op] / N - p) < 0.025, (op, cont[op] / N, p)


def test_pm_zero_nao_muda_e_pm_um_sempre_tenta(sp):
    rng = np.random.default_rng(7)
    ind = estado_meio(sp)
    assert all(O.mutate(sp, ind, rng, pm=0.0)[1] is None for _ in range(50))
    assert all(O.mutate(sp, ind, rng, pm=1.0)[1] is not None for _ in range(50))
    freq = np.mean([O.mutate(sp, ind, rng, pm=0.3)[1] is not None for _ in range(3000)])
    assert abs(freq - 0.3) < 0.03


def test_mutacao_respeita_limites_de_linhas_e_de_n(sp):
    rng = np.random.default_rng(8)
    base = sp.baseline()                                  # todas ativas: act não se aplica
    assert all(O.mutate(sp, base, rng, pm=1.0)[1] != "act" for _ in range(100))
    minimo = Individual(np.array([1] * sp.r_min + [0] * (sp.R - sp.r_min)), np.where(sp.mask, np.maximum(sp.n_min, 1), 0))
    ops = {O.mutate(sp, minimo, rng, pm=1.0)[1] for _ in range(100)}
    assert "deact" not in ops and "inc" not in ops        # em r_min e em n_min nada disso se aplica


def test_nao_altera_o_individuo_de_entrada(sp):
    rng = np.random.default_rng(9)
    ind = estado_meio(sp)
    y0, n0 = ind.y.copy(), ind.n.copy()
    O.mutate(sp, ind, rng, pm=1.0)
    O.crossover(sp, ind, sp.baseline(), rng)
    assert (ind.y == y0).all() and (ind.n == n0).all()


# ------------------------------------------------------------------- reprodução e população
def test_reproduce_gera_filhos_viaveis(ev, sp):
    rng = np.random.default_rng(10)
    pais = O.init_population(sp, 20, rng)
    for i in range(0, 20, 2):
        for k in O.reproduce(sp, pais[i], pais[i + 1], rng, pm=0.5):
            assert estatico_ok(ev, k.y, k.n)


def test_populacao_inicial(ev, sp):
    rng = np.random.default_rng(11)
    pop = O.init_population(sp, 40, rng)
    assert len(pop) == 40 and pop[0] == sp.baseline()
    assert all(estatico_ok(ev, p.y, p.n) for p in pop)
    chaves = {ev.key(p.y, p.n) for p in pop}
    assert len(chaves) >= 30                                           # diversidade
    dist = [np.abs(p.n - sp.n0).sum() for p in pop[1:]]
    assert min(dist) >= 0 and np.median(dist) > 0


def test_reprodutivel_com_semente(sp):
    a = O.init_population(sp, 10, 123)
    b = O.init_population(sp, 10, 123)
    c = O.init_population(sp, 10, 124)
    assert all(x == y for x, y in zip(a, b)) and any(x != y for x, y in zip(a, c))
