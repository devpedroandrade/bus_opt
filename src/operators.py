"""Operadores evolutivos sobre o cromossomo matricial ``M`` (R × (1 + H)):
cruzamento por rota, mutação mista (bit-flip na col. 0 + perturbação inteira nas cols. 1..H),
reparo de viabilidade estática e inicialização da população.

Tudo é função pura sobre ``Individual`` (matriz ``R × (1 + H)``) e um
``numpy.random.Generator`` (reprodutível com semente). Não depende de pymoo nem do MATSim.

CONVENÇÃO DE SINAL
------------------
``M[r, 1 + h]`` = nº de ônibus/viagens da rota ``r`` na faixa ``h``. MAIS ônibus =>
intervalo MENOR. Logo:
    M_inc (AUMENTA o headway)  =>  M[r, 1 + h] - 1
    M_dec (REDUZ  o headway)   =>  M[r, 1 + h] + 1
M_act / M_deact fazem bit-flip na coluna 0 (``M[r, 0]``): ligam/desligam uma rota.
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from individual import Individual

OPS = ("act", "deact", "inc", "dec")
MUT_PROBS = (0.15, 0.15, 0.35, 0.35)          # P(M_act), P(M_deact), P(M_inc), P(M_dec)


@dataclass
class SearchSpace:
    """Limites do espaço de busca em nível de rotas, extraídos do avaliador."""
    R: int
    H: int
    mask: np.ndarray                   # (R, H) bool: (rota, faixa) com serviço na baseline
    n_min: np.ndarray                  # (R, H) int: menor n (B_min) que respeita headway máximo (0 fora da mask)
    n_max: np.ndarray                  # (R,)   int: maior n (B_max) da rota
    n_base: np.ndarray                 # (R, H) int: n da baseline (0 fora da mask)
    r_min: int                         # mínimo de rotas ativas
    r_max: int                         # máximo de rotas ativas
    weight: np.ndarray                 # (R,) float: partidas da baseline por rota (prioriza rotas movimentadas)
    y0: np.ndarray                     # (R,) int: coluna 0 da baseline
    n0: np.ndarray                     # (R, H) int: colunas 1..H da baseline
    max_fleet: Optional[int] = None    # teto global opcional de frota ativa simultânea por faixa
    itin_band_routes: dict = field(default_factory=dict)   # {(k, h): [(dep_s, r), ...]} quando K < R
    itin_hw_lim: dict = field(default_factory=dict)        # {(k, h): limite_s} quando K < R
    itin_window: dict = field(default_factory=dict)        # {(k, h): (w0, W)} quando K < R

    @property
    def L(self):
        """Alias de compatibilidade para ``R`` (número de rotas)."""
        return self.R

    @classmethod
    def from_evaluator(cls, ev):
        b = ev.base
        itin_band_routes = {}
        if b.K < b.R:
            for k, rs in enumerate(b.itinerary_routes):
                for h in range(b.H):
                    entries = sorted(
                        (b.window[(r, h)][0], r) for r in rs if b.mask[r, h]
                    )
                    if len(entries) > 1:
                        itin_band_routes[(k, h)] = entries
        return cls(
            R=b.R,
            H=b.H,
            mask=b.mask.copy(),
            n_min=ev.n_min.copy(),
            n_max=b.n_max.copy(),
            n_base=np.where(b.mask, b.n_base, 0).astype(int),
            r_min=ev.r_min,
            r_max=ev.r_max,
            weight=b.c0.sum(axis=1).astype(float),
            y0=ev.y0.copy(),
            n0=ev.n0.copy(),
            max_fleet=getattr(ev.cfg, "max_fleet", None),
            itin_band_routes=itin_band_routes,
            itin_hw_lim=dict(getattr(ev, "itin_hw_lim", {})),
            itin_window=dict(getattr(b, "itinerary_window", {})),
        )

    def baseline(self):
        return Individual(self.y0, self.n0)


def _rng(r):
    if isinstance(r, np.random.Generator):
        return r
    if isinstance(r, np.random.RandomState):
        return np.random.default_rng(int(r.randint(0, 2**32 - 1)))
    return np.random.default_rng(r)


# ======================================================================================= reparo
def repair(sp, y, n, rng, zero_inactive=False):
    """Leva ``(y, n)`` para dentro das restrições estáticas. Devolve cópias ``(y_rep, n_rep)``.

    Regras aplicadas:
    1. Coluna 0 binarizada em ``{0, 1}``;
    2. Células com serviço (``sp.mask``) limitadas a ``[max(n_min, 1), n_max]`` (mantendo genes
       dormentes prontos para reativação viável); células sem serviço (``~sp.mask``) zeradas;
    3. Número de rotas ativas ajustado para ``[r_min, r_max]`` (reativação ponderada por
       ``sp.weight``; desativação uniforme);
    4. Se ``sp.max_fleet`` estiver configurado, reduz a frota efetiva por faixa (primeiro
       decrementando ``n`` até ``n_min``, depois desativando rotas acima de ``r_min``);
    5. Se ``zero_inactive=True``, zera explicitamente ``n[y == 0, :]`` no genótipo (caso
       contrário, a máscara de ativação é aplicada em ``phenotype()``, ``plan()`` e ``decode()``).
    """
    rng = _rng(rng)
    y = (np.asarray(y) != 0).astype(int).copy()
    n_in = np.asarray(n, dtype=int)

    lo = np.where(sp.mask, np.maximum(sp.n_min, 1), 0)
    hi = np.where(sp.mask, sp.n_max[:, None], 0)
    n_rep = np.clip(n_in, lo, hi).astype(int)

    # Reparo de headway de corredor (itinerário físico) quando K < R (blocos de viagem única)
    if sp.itin_band_routes and sp.itin_hw_lim:
        for kh, entries in sp.itin_band_routes.items():
            lim = sp.itin_hw_lim.get(kh)
            if lim is None:
                continue
            changed = True
            while changed and int(y.sum()) < sp.r_max:
                changed = False
                act_pos = [pos for pos, (_t, r) in enumerate(entries) if y[r] == 1]
                if not act_pos:
                    break
                if len(act_pos) == 1:
                    W_it = sp.itin_window.get(kh, (0.0, 0.0))[1]
                    if W_it > lim + 1e-6:
                        p0 = act_pos[0]
                        cand = p0 + 1 if p0 + 1 < len(entries) else p0 - 1
                        y[entries[cand][1]] = 1
                        changed = True
                    continue
                for a, b in zip(act_pos, act_pos[1:]):
                    if b - a > 1 and (entries[b][0] - entries[a][0]) > lim + 1e-6:
                        mid = (a + b) // 2
                        y[entries[mid][1]] = 1
                        changed = True
                        if int(y.sum()) >= sp.r_max:
                            break

    r_act = int(y.sum())
    if r_act < sp.r_min:
        off = np.flatnonzero(y == 0)
        w = sp.weight[off] + 1e-9
        chosen = rng.choice(off, size=sp.r_min - r_act, replace=False, p=w / w.sum())
        y[chosen] = 1
    elif r_act > sp.r_max:
        on = np.flatnonzero(y == 1)
        chosen = rng.choice(on, size=r_act - sp.r_max, replace=False)
        y[chosen] = 0

    if sp.max_fleet is not None:
        cap = int(sp.max_fleet)
        for h in range(sp.H):
            while True:
                active_h = np.flatnonzero((y == 1) & sp.mask[:, h])
                if not len(active_h):
                    break
                excess = int(n_rep[active_h, h].sum()) - cap
                if excess <= 0:
                    break
                reducible = active_h[n_rep[active_h, h] > lo[active_h, h]]
                if len(reducible):
                    r_pick = int(rng.choice(reducible))
                    n_rep[r_pick, h] -= 1
                elif int(y.sum()) > sp.r_min:
                    r_pick = int(rng.choice(active_h))
                    y[r_pick] = 0
                else:
                    break

    if zero_inactive:
        n_rep[y == 0, :] = 0

    return y, n_rep


def repair_matrix(sp, M, rng, zero_inactive=False):
    """Repara diretamente a matriz ``M`` ``(R, 1 + H)`` e devolve nova matriz reparada."""
    mat = np.asarray(M, dtype=int)
    y_rep, n_rep = repair(sp, mat[:, 0], mat[:, 1:], rng, zero_inactive=zero_inactive)
    return np.hstack([y_rep[:, None], n_rep]).astype(int)


def repair_individual(sp, ind, rng, zero_inactive=False):
    return Individual(*repair(sp, ind.y, ind.n, rng, zero_inactive=zero_inactive))


# ================================================================================== cruzamento
def crossover(sp, a, b, rng):
    """Cruzamento uniforme por LINHA DA MATRIZ (nível de rota): para cada rota ``r``, a linha
    inteira ``M[r, :] = [y_r, n_{r,0}, ..., n_{r,H-1}]`` vem de um dos pais; o 2º filho recebe
    o complemento. Preserva a coerência entre ativação e frota de cada rota."""
    rng = _rng(rng)
    take = rng.random(sp.R) < 0.5
    m1 = np.where(take[:, None], a.matrix, b.matrix)
    m2 = np.where(take[:, None], b.matrix, a.matrix)
    return Individual(m1), Individual(m2)


# ===================================================================================== mutação
def _available(sp, y, n):
    """Quais operadores são aplicáveis no estado atual e em quais células ``(r, h)``."""
    # Reparo de headway de corredor (itinerário físico) quando K < R (blocos de viagem única)
    if sp.itin_band_routes and sp.itin_hw_lim:
        for kh, entries in sp.itin_band_routes.items():
            lim = sp.itin_hw_lim.get(kh)
            if lim is None:
                continue
            changed = True
            while changed and int(y.sum()) < sp.r_max:
                changed = False
                act_pos = [pos for pos, (_t, r) in enumerate(entries) if y[r] == 1]
                if not act_pos:
                    break
                if len(act_pos) == 1:
                    W_it = sp.itin_window.get(kh, (0.0, 0.0))[1]
                    if W_it > lim + 1e-6:
                        p0 = act_pos[0]
                        cand = p0 + 1 if p0 + 1 < len(entries) else p0 - 1
                        y[entries[cand][1]] = 1
                        changed = True
                    continue
                for a, b in zip(act_pos, act_pos[1:]):
                    if b - a > 1 and (entries[b][0] - entries[a][0]) > lim + 1e-6:
                        mid = (a + b) // 2
                        y[entries[mid][1]] = 1
                        changed = True
                        if int(y.sum()) >= sp.r_max:
                            break

    r_act = int(y.sum())
    on = (y[:, None] == 1) & sp.mask
    lo = np.maximum(sp.n_min, 1)
    return {
        "act": (r_act < sp.r_max) and (r_act < sp.R),
        "deact": r_act > sp.r_min,
        "inc": on & (n > lo),                             # reduz ônibus sem violar B_min/headway
        "dec": on & (n < sp.n_max[:, None]),              # adiciona ônibus até B_max
    }


def mutate(sp, ind, rng, pm=0.2, probs=MUT_PROBS, n_steps=None):
    """Com probabilidade ``pm`` aplica mutação discreta sobre a matriz ``(R, 1 + H)``:
      * ``act`` / ``deact``: bit-flip na coluna 0 (``M[r, 0]``);
      * ``inc`` / ``dec``: perturbação inteira ``-1`` / ``+1`` em uma célula ativa ``M[r, 1 + h]``.

    Escala com ``R``: para espaços compactos (``R <= 50``) aplica 1 passo; para alta
    dimensionalidade (ex.: ``R = 1463``) aplica ``max(1, round(R / 100))`` passos por indivíduo
    mutado (salvo se ``n_steps`` for explicitamente informado), evitando estagnação da busca.
    Devolve ``(Individual, nome_do_operador | None)``. Não repara: chame ``repair_individual`` depois.
    """
    rng = _rng(rng)
    mat = ind.to_matrix()
    y, n = mat[:, 0], mat[:, 1:]
    if rng.random() >= pm:
        return Individual(mat), None

    steps = (1 if sp.R <= 50 else max(1, round(sp.R / 100))) if n_steps is None else max(1, int(n_steps))
    first_op = None
    for _ in range(steps):
        av = _available(sp, y, n)
        ok = [bool(av[op].any()) if isinstance(av[op], np.ndarray) else bool(av[op]) for op in OPS]
        p = np.where(ok, np.asarray(probs, float), 0.0)
        if p.sum() == 0:
            break
        op = OPS[int(rng.choice(4, p=p / p.sum()))]
        if first_op is None:
            first_op = op
        if op == "act":
            r = int(rng.choice(np.flatnonzero(y == 0)))
            y[r] = 1
            need = sp.mask[r] & (n[r] < np.maximum(sp.n_min[r], 1))
            if need.any():
                n[r, need] = np.maximum(sp.n_min[r, need], 1)
        elif op == "deact":
            r = int(rng.choice(np.flatnonzero(y == 1)))
            y[r] = 0
        else:
            rr, hh = av[op].nonzero()
            k = int(rng.integers(len(rr)))
            n[rr[k], hh[k]] += -1 if op == "inc" else 1
    return Individual(mat), first_op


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
    """Gera população inicial reparada de matrizes ``(R, 1 + H)``. O 1º indivíduo é a BASELINE.

    - ``light_frac`` dos demais: baseline com ``1..max_light`` mutações (vizinhança próxima);
    - o restante: coluna 0 com ``Bernoulli(p_active)`` e colunas ``1..H`` via
      ``round(n_base * lognormal(0, sigma))`` nas células com serviço (0 fora da máscara).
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
        y = (rng.random(sp.R) < p_active).astype(int)
        raw_n = np.rint(sp.n_base * rng.lognormal(0.0, sigma, size=(sp.R, sp.H))).astype(int)
        n = np.where(sp.mask, raw_n, 0)
        pop.append(Individual(*repair(sp, y, n, rng)))
    return pop
