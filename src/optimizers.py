"""Integração dos algoritmos NSGA-II e MOEA/D (pymoo) com o Evaluator e operadores do bus_opt.

Também concentra o registro dos quatro algoritmos comparados (NSGA-II, MOEA/D, SG-NSGA-II e SG-MOEA/D) e os
componentes do MOEA/D (pesos, vizinhança, função escalar e regra de substituição de Deb) reutilizados pelo
MOEA/D exato e pelo SG-MOEA/D em ``surrogate.py``.
"""
from dataclasses import dataclass, field
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pymoo.algorithms.moo.moead import MOEAD, default_decomp, default_ref_dirs
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation
from pymoo.core.population import Population
from pymoo.core.problem import Problem
from pymoo.core.repair import Repair
from pymoo.core.sampling import Sampling
from pymoo.core.termination import Termination
from pymoo.optimize import minimize
from pymoo.termination import get_termination
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.util.ref_dirs import get_reference_directions
from scipy.spatial.distance import cdist

from individual import Individual, phenotype_key
from metrics import feasibility_rate, mean_cv
from operators import MUT_PROBS, SearchSpace, crossover, init_population, mutate, repair
from protocol import SimLedger, eval_log, prefix_at_budget, status_counts


EXACT_ALGOS = ("nsga2", "moead")
SG_ALGOS = ("sg-nsga2", "sg-moead")
ALGO_LABELS = {
    "nsga2": "NSGA-II",
    "moead": "MOEA/D",
    "sg-nsga2": "SG-NSGA-II",
    "sg-moead": "SG-MOEA/D",
}
ALGO_GROUPS = {"exact": EXACT_ALGOS, "sg": SG_ALGOS, "all": EXACT_ALGOS + SG_ALGOS}


def algo_label(algo):
    """Nome de exibição do algoritmo (``nsga2`` -> ``NSGA-II``); ids desconhecidos voltam em maiúsculas."""
    return ALGO_LABELS.get(str(algo).lower(), str(algo).upper())


def expand_algos(name):
    """Expande ``exact``/``sg``/``all`` na lista de ids; um id isolado vira lista de um elemento."""
    key = str(name).lower().strip()
    if key in ALGO_GROUPS:
        return list(ALGO_GROUPS[key])
    if key in ALGO_LABELS:
        return [key]
    raise ValueError(f"Algoritmo desconhecido '{name}': use {', '.join(list(ALGO_LABELS) + list(ALGO_GROUPS))}")


def _extract_rng(kwargs, fallback=None):
    rs = kwargs.get("random_state")
    if isinstance(rs, np.random.Generator):
        return rs
    if rs is not None and hasattr(rs, "integers"):
        return np.random.default_rng(int(rs.integers(0, 2**32 - 1)))
    if rs is not None and hasattr(rs, "randint"):
        return np.random.default_rng(int(rs.randint(0, 2**32 - 1)))
    return fallback if isinstance(fallback, np.random.Generator) else np.random.default_rng(fallback)


def _operator_rngs(seed):
    ss = np.random.SeedSequence(seed)
    return [np.random.default_rng(child) for child in ss.spawn(4)]


class BusOptProblem(Problem):
    """Problema bi-objetivo (Z1, Z2) com 6 restrições normalizadas g_i <= 0 avaliado em lote."""

    def __init__(self, ev, sp=None, workers=1, seed=None):
        self.ev = ev
        self.sp = SearchSpace.from_evaluator(ev) if sp is None else sp
        self.workers = workers
        self.seed = ev.cfg.seed if seed is None else seed
        self.all_results = []
        self.all_individuals = []
        self.generations = []
        # contabilidade LÓGICA de simulações reais desta execução (ver protocol.SimLedger)
        self.ledger = SimLedger()
        self.sim_cum = []          # n_sim acumulado DEPOIS de cada resultado de ``all_results``
        self.gen_sim_cum = []      # n_sim acumulado ao fim de cada chamada de avaliação

        R, H = self.sp.R, self.sp.H
        xl_mat = np.hstack([
            np.zeros((R, 1), dtype=int),
            np.where(self.sp.mask, np.maximum(self.sp.n_min, 1), 0).astype(int),
        ])
        xu_mat = np.hstack([
            np.ones((R, 1), dtype=int),
            np.where(self.sp.mask, self.sp.n_max[:, None], 0).astype(int),
        ])
        super().__init__(
            n_var=R * (1 + H), n_obj=2, n_ieq_constr=6, xl=xl_mat.ravel(), xu=xu_mat.ravel(), vtype=int
        )

    def _evaluate(self, X, out, *args, **kwargs):
        inds = [Individual.from_vector(row, self.sp.R, self.sp.H) for row in X]
        results = self.ev.evaluate_many(inds, workers=self.workers, seed=self.seed)
        self.all_individuals.extend(inds)
        self.all_results.extend(results)
        self.generations.append(results)
        self.sim_cum.extend(self.ledger.register(results))
        self.gen_sim_cum.append(int(self.ledger.n_sim))
        out["F"] = np.array([r.f for r in results], dtype=float)
        out["G"] = np.array([r.g_vector() for r in results], dtype=float)


class BusSampling(Sampling):
    """Amostragem inicial centrada na baseline e reparada (operators.init_population)."""

    def __init__(self, sp, light_frac=0.3, max_light=3, sigma=0.35, p_active=0.9, seed=None):
        super().__init__()
        self.sp = sp
        self.light_frac = light_frac
        self.max_light = max_light
        self.sigma = sigma
        self.p_active = p_active
        self.rng = np.random.default_rng(seed)

    def _do(self, problem, n_samples, **kwargs):
        rng = _extract_rng(kwargs, fallback=self.rng)
        pop = init_population(
            self.sp,
            n_samples,
            rng,
            light_frac=self.light_frac,
            max_light=self.max_light,
            sigma=self.sigma,
            p_active=self.p_active,
        )
        return np.array([ind.to_vector() for ind in pop], dtype=int)


class BusCrossover(Crossover):
    """Cruzamento em nível de rota/linha (operators.crossover)."""

    def __init__(self, sp, prob=0.9, seed=None):
        super().__init__(n_parents=2, n_offsprings=2, prob=prob)
        self.sp = sp
        self.rng = np.random.default_rng(seed)

    def _do(self, problem, X, **kwargs):
        rng = _extract_rng(kwargs, fallback=self.rng)
        _, n_matings, n_var = X.shape
        Y = np.empty((2, n_matings, n_var), dtype=int)
        for k in range(n_matings):
            p1 = Individual.from_vector(X[0, k], self.sp.R, self.sp.H)
            p2 = Individual.from_vector(X[1, k], self.sp.R, self.sp.H)
            c1, c2 = crossover(self.sp, p1, p2, rng)
            Y[0, k] = c1.to_vector()
            Y[1, k] = c2.to_vector()
        return Y


class BusMutation(Mutation):
    """Mutação discreta {M_act, M_deact, M_inc, M_dec} (operators.mutate)."""

    def __init__(self, sp, pm=0.2, probs=MUT_PROBS, seed=None):
        super().__init__(prob=1.0)
        self.sp = sp
        self.pm = pm
        self.probs = probs
        self.rng = np.random.default_rng(seed)

    def _do(self, problem, X, **kwargs):
        rng = _extract_rng(kwargs, fallback=self.rng)
        Y = np.empty_like(X, dtype=int)
        for i, row in enumerate(X):
            ind = Individual.from_vector(row, self.sp.R, self.sp.H)
            mutated, _ = mutate(self.sp, ind, rng, pm=self.pm, probs=self.probs)
            Y[i] = mutated.to_vector()
        return Y


class BusRepair(Repair):
    """Reparo estático de limites de frota e rotas ativas (operators.repair)."""

    def __init__(self, sp, seed=None):
        super().__init__()
        self.sp = sp
        self.rng = np.random.default_rng(seed)

    def _do(self, problem, X, **kwargs):
        rng = _extract_rng(kwargs, fallback=self.rng)
        Y = np.empty_like(X, dtype=int)
        for i, row in enumerate(X):
            ind = Individual.from_vector(row, self.sp.R, self.sp.H)
            y_rep, n_rep = repair(self.sp, ind.y, ind.n, rng)
            Y[i] = Individual(y_rep, n_rep).to_vector()
        return Y


def moead_ref_dirs(pop_size):
    """Vetores de peso uniformes para 2 objetivos (um por subproblema)."""
    return get_reference_directions("uniform", 2, n_partitions=max(1, pop_size - 1))


def moead_neighborhoods(ref_dirs, n_neighbors):
    """Índices dos ``n_neighbors`` vetores de peso mais próximos de cada subproblema (inclui o próprio)."""
    return np.argsort(cdist(ref_dirs, ref_dirs), axis=1, kind="quicksort")[:, :n_neighbors]


def moead_scalarize(decomposition, F, weights, ideal, nadir=None):
    """Valor escalar da função de decomposição do MOEA/D com normalização por ``(ideal, nadir)``.

    Sem normalização, objetivos em escalas distintas (ex.: Z1 ~ 10 min vs. Z2 ~ 10^4 km) fazem a
    decomposição de Tchebicheff colapsar quase todos os subproblemas para o objetivo de maior magnitude.
    """
    F = np.asarray(F, dtype=float)
    ideal = np.asarray(ideal, dtype=float)
    if nadir is not None:
        span = np.asarray(nadir, dtype=float) - ideal
        span = np.where(span > 1e-9, span, 1.0)
        Fn = (F - ideal) / span
        val = decomposition.do(Fn, weights=weights, ideal_point=np.zeros_like(ideal))
    else:
        val = decomposition.do(F, weights=weights, ideal_point=ideal)
    return np.asarray(val, dtype=float).ravel()


def moead_replace_mask(fv_off, cv_off, fv_pop, cv_pop):
    """Regra de substituição de Deb na vizinhança: devolve a máscara dos vizinhos que o filho substitui.

    Ambos viáveis: vence o menor valor escalar. Filho viável contra vizinho inviável: substitui.
    Ambos inviáveis: vence a menor violação (CV). Filho inviável contra vizinho viável: não substitui.
    """
    mask = np.zeros(len(fv_pop), dtype=bool)
    for i in range(len(fv_pop)):
        if cv_off <= 0.0 and cv_pop[i] <= 0.0:
            mask[i] = fv_off[i] < fv_pop[i]
        elif cv_off <= 0.0 and cv_pop[i] > 0.0:
            mask[i] = True
        elif cv_off > 0.0 and cv_pop[i] > 0.0:
            mask[i] = cv_off < cv_pop[i]
    return mask


class ConstrainedMOEAD(MOEAD):
    """MOEA/D com dominância restrita de Deb (CV + decomposição normalizada) e avaliação em lote.

    Correções sobre o MOEA/D padrão do pymoo:
      1. Normaliza os objetivos por ``(ideal, nadir)`` antes da decomposição de Tchebicheff
         (evita colapso de escala entre Z1 [min] e Z2 [km]);
      2. Atualiza ``ideal`` e ``nadir`` apenas a partir de soluções VIÁVEIS (evita que indivíduos
         inviáveis com Z2 artificialmente baixo distorçam o ponto ideal);
      3. Gera e avalia o lote da geração inteira de uma vez (``Population.create``), habilitando
         deduplicação e paralelismo real via ``workers > 1``.
    """

    def _setup(self, problem, **kwargs):
        if self.ref_dirs is None:
            self.ref_dirs = default_ref_dirs(problem.n_obj)
        self.pop_size = len(self.ref_dirs)
        self.neighbors = moead_neighborhoods(self.ref_dirs, self.n_neighbors)
        if self.decomposition is None:
            self.decomposition = default_decomp(problem)
        self.nadir = None
        self._has_feasible_ideal = False

    @staticmethod
    def _pop_cv(pop):
        g = pop.get("G")
        if g is None or len(g) == 0:
            return np.zeros(len(pop), dtype=float)
        return np.sum(np.maximum(0.0, np.asarray(g, dtype=float)), axis=1)

    def _refresh_bounds(self, extra=None):
        """Atualiza ``ideal`` e ``nadir`` usando preferencialmente soluções viáveis (CV <= 0)."""
        pops = [self.pop] + ([extra] if extra is not None and len(extra) else [])
        F = np.vstack([np.asarray(p.get("F"), dtype=float) for p in pops])
        CV = np.concatenate([self._pop_cv(p) for p in pops])
        feas = CV <= 1e-9
        if feas.any():
            Ff = F[feas]
            if not self._has_feasible_ideal or self.ideal is None:
                self.ideal = Ff.min(axis=0)
                self._has_feasible_ideal = True
            else:
                self.ideal = np.minimum(self.ideal, Ff.min(axis=0))
            self.nadir = Ff.max(axis=0)
        else:
            self.ideal = F.min(axis=0) if self.ideal is None else np.minimum(self.ideal, F.min(axis=0))
            self.nadir = F.max(axis=0)

    def _initialize_advance(self, infills=None, **kwargs):
        super()._initialize_advance(infills=infills, **kwargs)
        self._refresh_bounds()

    def _next(self):
        pop = self.pop
        order = self.random_state.permutation(len(pop))
        offs = []
        for k in order:
            P = self.selection.do(
                self.problem,
                pop,
                1,
                self.mating.crossover.n_parents,
                neighbors=[self.neighbors[k]],
                random_state=self.random_state,
            )
            off = self.random_state.choice(
                self.mating.do(
                    self.problem,
                    pop,
                    1,
                    parents=P,
                    n_max_iterations=1,
                    random_state=self.random_state,
                )
            )
            offs.append(off)

        batch = yield Population.create(*offs)
        self._refresh_bounds(extra=batch)
        for k, off_ind in zip(order, batch):
            self._replace(k, off_ind)
        self._refresh_bounds()

    def _replace(self, k, off):
        N = self.neighbors[k]
        subpop = self.pop[N]
        f_pop = subpop.get("F")
        g_pop = subpop.get("G")

        off_ind = off[0] if hasattr(off, "__len__") else off
        f_off = np.repeat(np.atleast_2d(off_ind.F), len(N), axis=0)
        g_off = getattr(off_ind, "G", None)

        cv_pop = (
            np.sum(np.maximum(0.0, g_pop), axis=1)
            if g_pop is not None and len(g_pop) > 0
            else np.zeros(len(N), dtype=float)
        )
        cv_off = float(np.sum(np.maximum(0.0, g_off))) if g_off is not None else 0.0

        fv_pop = moead_scalarize(self.decomposition, f_pop, self.ref_dirs[N], self.ideal, self.nadir)
        fv_off = moead_scalarize(self.decomposition, f_off, self.ref_dirs[N], self.ideal, self.nadir)
        replace_mask = moead_replace_mask(fv_off, cv_off, fv_pop, cv_pop)

        chosen = np.flatnonzero(replace_mask)
        n_replace = getattr(self, "n_replace", None)
        if n_replace is not None and len(chosen) > n_replace:
            chosen = self.random_state.choice(chosen, size=n_replace, replace=False)

        for idx in chosen:
            self.pop[N[idx]] = off_ind.copy()


class SimBudgetTermination(Termination):
    """Termina quando a execução já gastou ``budget`` simulações reais DISTINTAS.

    O ``n_gen`` do pymoo conta gerações, e uma geração inclui duplicatas de fenótipo e acertos de cache
    que não custam simulação: com ``n_gen`` fixo, o orçamento real dos algoritmos exatos fica abaixo do
    nominal e deixa de ser comparável ao dos SG-. Aqui o orçamento é medido no ``SimLedger`` do problema.

    O pymoo só consulta o término ao fim de cada geração; por isso a execução pode passar do orçamento
    em até uma geração. As métricas descartam o excesso (``protocol.prefix_at_budget``).
    Guardas contra laço sem fim: ``max_gen`` e ``patience`` (gerações seguidas sem nenhuma simulação nova).
    ``reason`` registra por que parou: ``budget``, ``max_gen`` ou ``stagnation``.
    """

    def __init__(self, budget, max_gen, patience=5):
        super().__init__()
        self.budget, self.max_gen, self.patience = int(budget), int(max_gen), int(patience)
        self.reason = None
        self._last, self._stall = -1, 0

    def _update(self, algorithm):
        n_sim = algorithm.problem.ledger.n_sim
        self._stall = self._stall + 1 if n_sim == self._last else 0
        self._last = n_sim
        if n_sim >= self.budget:
            self.reason = "budget"
        elif algorithm.n_gen >= self.max_gen:
            self.reason = "max_gen"
        elif self._stall >= self.patience:
            self.reason = "stagnation"
        return 1.0 if self.reason else min(0.999, n_sim / max(self.budget, 1))


def build_nsga2(sp, pop_size=40, pc=0.9, pm=0.2, probs=MUT_PROBS, eliminate_duplicates=True, seed=None):
    """Constrói instância do NSGA-II configurada com os operadores do domínio."""
    r_samp, r_cross, r_mut, r_rep = _operator_rngs(seed)
    return NSGA2(
        pop_size=pop_size,
        sampling=BusSampling(sp, seed=r_samp),
        crossover=BusCrossover(sp, prob=pc, seed=r_cross),
        mutation=BusMutation(sp, pm=pm, probs=probs, seed=r_mut),
        repair=BusRepair(sp, seed=r_rep),
        eliminate_duplicates=eliminate_duplicates,
    )


def build_moead(
    sp, pop_size=40, n_neighbors=15, prob_neighbor_mating=0.9, pc=0.9, pm=0.2, probs=MUT_PROBS, seed=None
):
    """Constrói instância do MOEA/D com restrições e direções uniformes para 2 objetivos."""
    r_samp, r_cross, r_mut, r_rep = _operator_rngs(seed)
    ref_dirs = moead_ref_dirs(pop_size)
    neighbors = min(n_neighbors, len(ref_dirs))
    return ConstrainedMOEAD(
        ref_dirs=ref_dirs,
        n_neighbors=neighbors,
        prob_neighbor_mating=prob_neighbor_mating,
        sampling=BusSampling(sp, seed=r_samp),
        crossover=BusCrossover(sp, prob=pc, seed=r_cross),
        mutation=BusMutation(sp, pm=pm, probs=probs, seed=r_mut),
        repair=BusRepair(sp, seed=r_rep),
    )


def moead_components(ev, sp, pop_size, n_neighbors):
    """Pesos, vizinhanças e função escalar do MOEA/D, compartilhados pelo MOEA/D e pelo SG-MOEA/D."""
    ref_dirs = moead_ref_dirs(pop_size)
    neighbors = moead_neighborhoods(ref_dirs, min(n_neighbors, len(ref_dirs)))
    decomposition = default_decomp(BusOptProblem(ev, sp=sp))
    return ref_dirs, neighbors, decomposition


def _extract_aligned_front(problem, mask=None):
    """Extrai (front_f, front_individuals) alinhados 1-a-1 do conjunto viável não-dominado."""
    if mask is None:
        sp = getattr(problem, "sp", None)
        mask = getattr(sp, "mask", None)
    seen = set()
    good_inds = []
    good_f = []

    for ind, r in zip(problem.all_individuals, problem.all_results):
        if not (r.feasible and r.measured):
            continue
        key = phenotype_key(ind.y, ind.n, mask=mask)
        if key in seen:
            continue
        seen.add(key)
        good_inds.append(ind.copy())
        good_f.append(r.f)

    if not good_f:
        return np.zeros((0, 2), dtype=float), []

    F_good = np.asarray(good_f, dtype=float)
    nds_idx = NonDominatedSorting().do(F_good, only_non_dominated_front=True)
    front_f = F_good[nds_idx]
    front_inds = [good_inds[i] for i in nds_idx]

    order = np.lexsort((front_f[:, 1], front_f[:, 0]))
    return front_f[order], [front_inds[i] for i in order]


@dataclass
class OptimizationResult:
    """Resultado de uma execução.

    ``all_results`` guarda TODAS as avaliações pedidas, em ordem cronológica; ``sim_cum`` (paralelo)
    é o nº de simulações reais distintas acumulado após cada uma. ``budget`` é o orçamento em
    simulações reais: fronteira, contagens e status (``to_dict``) valem para o prefixo que cabe nele,
    e ``eval_log`` guarda o histórico inteiro para recortar em qualquer orçamento menor depois.
    """
    algorithm: str
    seed: int
    pop_size: int
    n_gen: int
    front_f: np.ndarray
    front_individuals: list
    all_results: list
    gen_summary: list = field(default_factory=list)
    runtime_s: float = 0.0
    sim_cum: list = field(default_factory=list)
    budget: int = None
    n_sim: int = 0                    # simulações reais distintas gastas (pode passar de ``budget``)
    sim_cost_s: float = 0.0           # soma dos tempos ORIGINAIS dessas simulações (independe do cache)
    stop_reason: str = None
    matsim_seed: int = None

    def results_at_budget(self):
        """Prefixo cronológico de ``all_results`` que cabe em ``budget`` simulações reais."""
        if not self.sim_cum:
            return list(self.all_results)
        return list(self.all_results[: prefix_at_budget(self.sim_cum, self.budget)])

    def to_dict(self):
        res = self.results_at_budget()
        n_sim_b = int(self.sim_cum[len(res) - 1]) if self.sim_cum and len(res) else 0
        # Recorta também sim_cost_s ao orçamento (não contabiliza simulações excedentes da última geração)
        led_b = SimLedger()
        led_b.register(res)
        sim_cost_b = float(led_b.cost_s) if self.sim_cum else float(self.sim_cost_s)
        return {
            "algorithm": self.algorithm,
            "seed": self.seed,
            "pop_size": self.pop_size,
            "n_gen": self.n_gen,
            "runtime_s": round(self.runtime_s, 3),
            "matsim_seed": self.matsim_seed,
            "budget": self.budget,
            "n_sim": int(self.n_sim),
            "n_sim_at_budget": n_sim_b,
            "sim_cost_s": round(sim_cost_b, 3),
            "stop_reason": self.stop_reason,
            "n_evaluations": len(res),
            "n_requests_total": len(self.all_results),
            "n_feasible": int(sum(r.feasible for r in res)),
            "feasibility_rate": feasibility_rate(res),
            "mean_cv": mean_cv(res),
            "status": status_counts(res),
            "front_f": self.front_f.tolist(),
            "front_genotypes": [
                {"y": ind.y.tolist(), "n": ind.n.tolist(), "M": ind.matrix.tolist()}
                for ind in self.front_individuals
            ],
            "gen_summary": self.gen_summary,
            "eval_log": eval_log(self.all_results, self.sim_cum) if self.sim_cum else [],
        }

    def save_json(self, path):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2))


def _stop_reason(res, termination, problem, budget):
    """Por que a execução parou. O ``minimize`` do pymoo pode trabalhar com uma CÓPIA do objeto de término, e
    é nela que ``reason`` é preenchido: por isso lê-se primeiro de ``res.algorithm.termination``."""
    used = getattr(getattr(res, "algorithm", None), "termination", None)
    for t in (used, termination):
        reason = getattr(t, "reason", None)
        if reason:
            return reason
    return "budget" if problem.ledger.n_sim >= budget else "unknown"


def run_algorithm(
    ev,
    algo="nsga2",
    pop_size=40,
    n_gen=20,
    seed=42,
    workers=1,
    pc=0.9,
    pm=0.2,
    probs=MUT_PROBS,
    n_neighbors=15,
    verbose=False,
    budget=None,
    matsim_seed=None,
    max_gen_factor=3.0,
    patience=5,
):
    """Executa NSGA-II ou MOEA/D via pymoo e devolve OptimizationResult.

    ``budget``: orçamento em simulações reais DISTINTAS (ver ``SimBudgetTermination``). É o modo do
    protocolo de comparação, em que todos os algoritmos gastam o mesmo número de simulações. A execução
    para no orçamento, em ``max_gen_factor * budget / pop_size`` gerações ou após ``patience`` gerações
    sem simulação nova; a fronteira e as contagens valem para o prefixo que cabe no orçamento.
    Sem ``budget`` (padrão, comportamento antigo) a parada é por ``n_gen`` e nada é recortado.

    ``matsim_seed``: semente do MATSim desta execução (padrão: ``ev.cfg.seed``).
    """
    sp = SearchSpace.from_evaluator(ev)
    msim = int(ev.cfg.seed if matsim_seed is None else matsim_seed)
    problem = BusOptProblem(ev, sp=sp, workers=workers, seed=msim)

    algo_name = algo.lower().strip()
    if algo_name == "nsga2":
        algorithm = build_nsga2(sp, pop_size=pop_size, pc=pc, pm=pm, probs=probs, seed=seed)
    elif algo_name == "moead":
        algorithm = build_moead(
            sp, pop_size=pop_size, n_neighbors=n_neighbors, pc=pc, pm=pm, probs=probs, seed=seed
        )
    else:
        raise ValueError(f"Algoritmo desconhecido '{algo}': use 'nsga2' ou 'moead'")

    if budget is None:
        termination = get_termination("n_gen", n_gen)
    else:
        max_gen = max(int(n_gen), int(np.ceil(max_gen_factor * budget / max(pop_size, 1))))
        termination = SimBudgetTermination(budget, max_gen=max_gen, patience=patience)
    res = minimize(
        problem,
        algorithm,
        termination,
        seed=seed,
        return_least_infeasible=True,
        verbose=verbose,
    )

    n_keep = prefix_at_budget(problem.sim_cum, budget)
    at_budget = SimpleNamespace(
        all_individuals=problem.all_individuals[:n_keep],
        all_results=problem.all_results[:n_keep],
        sp=sp,
    )
    front_f, front_inds = _extract_aligned_front(at_budget, mask=sp.mask)

    gen_summary = []
    for g_idx, g_res in enumerate(problem.generations):
        g_good = [r for r in g_res if r.feasible and r.measured]
        gen_summary.append({
            "gen": g_idx,
            "n_eval": len(g_res),
            "n_sim_cum": int(problem.gen_sim_cum[g_idx]),
            "n_feasible": len(g_good),
            "feasibility_rate": feasibility_rate(g_res),
            "mean_cv": mean_cv(g_res),
            "min_z1": float(min(r.f[0] for r in g_good)) if g_good else None,
            "min_z2": float(min(r.f[1] for r in g_good)) if g_good else None,
        })

    runtime_s = float(getattr(res, "exec_time", 0.0) or 0.0)
    return OptimizationResult(
        algorithm=algo_name,
        seed=seed,
        pop_size=pop_size,
        n_gen=n_gen,
        front_f=front_f,
        front_individuals=front_inds,
        all_results=problem.all_results,
        gen_summary=gen_summary,
        runtime_s=runtime_s,
        sim_cum=list(problem.sim_cum),
        budget=None if budget is None else int(budget),
        n_sim=int(problem.ledger.n_sim),
        sim_cost_s=float(problem.ledger.cost_s),
        stop_reason="n_gen" if budget is None else _stop_reason(res, termination, problem, budget),
        matsim_seed=msim,
    )
