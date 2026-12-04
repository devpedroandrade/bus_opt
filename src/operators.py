"""Operadores evolutivos sobre o genótipo (y, n): cruzamento, mutação, reparo e população inicial.

Tudo é função pura sobre ``Individual`` e um ``numpy.random.Generator`` (reprodutível com semente).
Não depende de pymoo nem do MATSim: o ``SearchSpace`` guarda só os limites do problema.

CONVENÇÃO DE SINAL (a que mais confunde)
----------------------------------------
n = nº de ônibus da linha na faixa. MAIS ônibus => intervalo MENOR. Logo, como no artigo:
    M_inc (AUMENTA o headway)  =>  n - 1 em UM gene (l, h)
    M_dec (REDUZ  o headway)   =>  n + 1 em UM gene (l, h)
M_act / M_deact ligam / desligam uma linha (y_l); os n dela ficam guardados (genes dormentes).

Fluxo de reprodução (``reproduce``): cruzamento por LINHA -> mutação (prob. pm) -> reparo.
O reparo usa ``ev.n_min`` (menor n que respeita o headway máximo): é ele que torna as restrições
ESTÁTICAS (Rmin/Rmax e headway) satisfeitas por construção. Score e cobertura dependem do MATSim e
continuam sendo tratadas como restrição (CV) pelo avaliador.
"""
from dataclasses import dataclass

import numpy as np

from individual import Individual

OPS = ("act", "deact", "inc", "dec")
MUT_PROBS = (0.15, 0.15, 0.35, 0.35)          # P(M_act), P(M_deact), P(M_inc), P(M_dec)  (artigo, seção 3)


@dataclass
class SearchSpace:
    """Limites do problema, extraídos do avaliador (``SearchSpace.from_evaluator(ev)``)."""
    L: int
    H: int
    mask: np.ndarray        # (L, H) bool: (linha, faixa) com serviço na baseline
    n_min: np.ndarray       # (L, H) menor n que respeita o headway máximo
    n_max: np.ndarray       # (L,)   maior n da linha
    n_base: np.ndarray      # (L, H) n da baseline (>= 1)
    r_min: int
    r_max: int
    weight: np.ndarray      # (L,) viagens da baseline por linha (reativar prefere linhas movimentadas)
    y0: np.ndarray
    n0: np.ndarray

    @classmethod
    def from_evaluator(cls, ev):
        b = ev.base
        return cls(L=b.L, H=b.H, mask=b.mask.copy(), n_min=ev.n_min.copy(), n_max=b.n_max.copy(),
                   n_base=np.where(b.mask, b.n_base, 1).astype(int), r_min=ev.r_min, r_max=ev.r_max,
                   weight=b.c0.sum(axis=1).astype(float), y0=ev.y0.copy(), n0=ev.n0.copy())

    def baseline(self):
        return Individual(self.y0, self.n0)


def _rng(r):
    if isinstance(r, np.random.Generator):
        return r
    if isinstance(r, np.random.RandomState):
        return np.random.default_rng(int(r.randint(0, 2**32 - 1)))
    return np.random.default_rng(r)


# ======================================================================================= reparo
def repair(sp, y, n, rng):
    """Leva (y, n) para dentro das restrições estáticas. Devolve (y, n) novos; não altera os de entrada.

    1. n limitado a [n_min, n_max] em TODOS os genes (os dormentes também, para uma reativação futura
       já voltar viável);
    2. nº de linhas ativas dentro de [r_min, r_max]: se faltar, reativa linhas sorteadas com
       probabilidade proporcional às viagens da baseline; se sobrar, desativa sorteando por igual.
    """
    rng = _rng(rng)
    y = (np.asarray(y) != 0).astype(int)
    n = np.clip(np.asarray(n).astype(int), np.maximum(sp.n_min, 1), sp.n_max[:, None])
    R = int(y.sum())
    if R < sp.r_min:
        off = np.flatnonzero(y == 0)
        w = sp.weight[off] + 1e-9
        y[rng.choice(off, size=sp.r_min - R, replace=False, p=w / w.sum())] = 1
    elif R > sp.r_max:
        y[rng.choice(np.flatnonzero(y == 1), size=R - sp.r_max, replace=False)] = 0
    return y, n


def repair_individual(sp, ind, rng):
    return Individual(*repair(sp, ind.y, ind.n, rng))


# ================================================================================== cruzamento
def crossover(sp, a, b, rng):
    """Cruzamento em nível de LINHA (rota): para cada linha, (y_l, n_l,:) vem INTEIRO de um dos pais;
    o 2º filho recebe o complemento. Preserva a coerência de cada linha (artigo, seção 2)."""
    rng = _rng(rng)
    take = rng.random(sp.L) < 0.5
    y1, y2 = np.where(take, a.y, b.y), np.where(take, b.y, a.y)
    n1 = np.where(take[:, None], a.n, b.n)
    n2 = np.where(take[:, None], b.n, a.n)
    return Individual(y1, n1), Individual(y2, n2)


# ===================================================================================== mutação
def _available(sp, y, n):
    """Quais operadores são aplicáveis agora, e onde (nunca desperdiça a mutação)."""
    R = int(y.sum())
    on = (y[:, None] == 1) & sp.mask
    return {"act": (R < sp.r_max) and (R < sp.L),
            "deact": R > sp.r_min,
            "inc": on & (n > sp.n_min),                      # dá para tirar um ônibus sem estourar o headway
            "dec": on & (n < sp.n_max[:, None])}             # dá para pôr um ônibus


def mutate(sp, ind, rng, pm=0.2, probs=MUT_PROBS):
    """Com probabilidade ``pm`` aplica UM operador (sorteado por ``probs``, restrito aos aplicáveis).

    Devolve (Individual, nome_do_operador | None). Não repara: chame ``repair_individual`` depois.
    """
    rng = _rng(rng)
    y, n = ind.y.copy(), ind.n.copy()
    if rng.random() >= pm:
        return Individual(y, n), None
    av = _available(sp, y, n)
    ok = [bool(av[op].any()) if isinstance(av[op], np.ndarray) else bool(av[op]) for op in OPS]
    p = np.where(ok, np.asarray(probs, float), 0.0)
    if p.sum() == 0:
        return Individual(y, n), None
    op = OPS[rng.choice(4, p=p / p.sum())]
    if op == "act":
        y[rng.choice(np.flatnonzero(y == 0))] = 1
    elif op == "deact":
        y[rng.choice(np.flatnonzero(y == 1))] = 0
    else:
        l, h = av[op].nonzero()[0], av[op].nonzero()[1]
        k = rng.integers(len(l))
        n[l[k], h[k]] += -1 if op == "inc" else 1
    return Individual(y, n), op


def reproduce(sp, a, b, rng, pm=0.2, pc=0.9, probs=MUT_PROBS):
    """cruzamento (prob. pc) -> mutação (prob. pm, em cada filho) -> reparo. Devolve 2 filhos."""
    rng = _rng(rng)
    c1, c2 = crossover(sp, a, b, rng) if rng.random() < pc else (a.copy(), b.copy())
    kids = []
    for c in (c1, c2):
        c, _ = mutate(sp, c, rng, pm, probs)
        kids.append(repair_individual(sp, c, rng))
    return kids


# ============================================================================ população inicial
def init_population(sp, size, rng, light_frac=0.3, max_light=3, sigma=0.35, p_active=0.9):
    """População inicial reparada. O 1º indivíduo é a BASELINE.

    - ``light_frac`` dos demais: a baseline com 1..``max_light`` mutações (vizinhança próxima, onde a
      cobertura e o score tendem a ser viáveis);
    - o resto: n = n_base * lognormal(0, sigma) (centrado na baseline, não uniforme) e cada linha
      ativa com prob. ``p_active``.
    Sortear n uniformemente em [1, n_max] deixa só ~5% estaticamente viáveis e quase nada viável
    na simulação; por isso a amostragem é ao redor da baseline.
    """
    rng = _rng(rng)
    pop = [sp.baseline()]
    n_light = int(round(light_frac * (size - 1)))
    for _ in range(min(n_light, size - 1)):
        ind = sp.baseline()
        for _k in range(int(rng.integers(1, max_light + 1))):
            ind, _ = mutate(sp, ind, rng, pm=1.0)
        pop.append(repair_individual(sp, ind, rng))
    while len(pop) < size:
        y = (rng.random(sp.L) < p_active).astype(int)
        n = np.rint(sp.n_base * rng.lognormal(0.0, sigma, size=(sp.L, sp.H))).astype(int)
        pop.append(Individual(*repair(sp, y, n, rng)))
    return pop