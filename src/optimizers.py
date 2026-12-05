"""Integração dos algoritmos NSGA-II e MOEA/D (pymoo) com o Evaluator e operadores do bus_opt.

Também concentra o registro dos quatro algoritmos comparados (NSGA-II, MOEA/D, SG-NSGA-II e SG-MOEA/D) e os
componentes do MOEA/D (pesos, vizinhança, função escalar e regra de substituição de Deb) reutilizados pelo
MOEA/D exato e pelo SG-MOEA/D em ``surrogate.py``.
"""
from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np
from pymoo.algorithms.moo.moead import MOEAD, default_decomp, default_ref_dirs
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation
from pymoo.core.problem import Problem
from pymoo.core.repair import Repair
from pymoo.core.sampling import Sampling
from pymoo.optimize import minimize
from pymoo.termination import get_termination
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.util.ref_dirs import get_reference_directions
from scipy.spatial.distance import cdist

from individual import Individual
from metrics import feasibility_rate, mean_cv
from operators import MUT_PROBS, SearchSpace, crossover, init_population, mutate, repair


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

        L, H = self.sp.L, self.sp.H
        xl = np.concatenate([np.zeros(L, dtype=int), np.maximum(self.sp.n_min, 1).ravel()])
        xu = np.concatenate([np.ones(L, dtype=int), np.repeat(self.sp.n_max, H)])
        super().__init__(n_var=L + L * H, n_obj=2, n_ieq_constr=6, xl=xl, xu=xu, vtype=int)

    def _evaluate(self, X, out, *args, **kwargs):
        inds = [Individual.from_vector(row, self.sp.L, self.sp.H) for row in X]
        results = self.ev.evaluate_many(inds, workers=self.workers, seed=self.seed)
        self.all_individuals.extend(inds)
        self.all_results.extend(results)
        self.generations.append(results)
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
            p1 = Individual.from_vector(X[0, k], self.sp.L, self.sp.H)
            p2 = Individual.from_vector(X[1, k], self.sp.L, self.sp.H)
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
            ind = Individual.from_vector(row, self.sp.L, self.sp.H)
            mutated, _ = mutate(self.sp, ind, rng, pm=self.pm, probs=self.probs)
            Y[i] = mutated.to_vector()
        return Y


class BusRepair(Repair):
    """Reparo estático de limites de frota e linhas ativas (operators.repair)."""

    def __init__(self, sp, seed=None):
        super().__init__()
        self.sp = sp
        self.rng = np.random.default_rng(seed)

    def _do(self, problem, X, **kwargs):
        rng = _extract_rng(kwargs, fallback=self.rng)
        Y = np.empty_like(X, dtype=int)
        for i, row in enumerate(X):
            ind = Individual.from_vector(row, self.sp.L, self.sp.H)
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
    """Valor escalar da função de decomposição do MOEA/D para cada linha de ``F`` e seu vetor de peso."""
    return decomposition.do(F, weights=weights, ideal_point=ideal, nadir_point=nadir)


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
    """MOEA/D com dominância restrita de Deb (CV + decomposição) na substituição da vizinhança."""

    def _setup(self, problem, **kwargs):
        if self.ref_dirs is None:
            self.ref_dirs = default_ref_dirs(problem.n_obj)
        self.pop_size = len(self.ref_dirs)

        self.neighbors = moead_neighborhoods(self.ref_dirs, self.n_neighbors)

        if self.decomposition is None:
            self.decomposition = default_decomp(problem)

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

        nadir = getattr(self, "nadir", None)
        fv_pop = moead_scalarize(self.decomposition, f_pop, self.ref_dirs[N], self.ideal, nadir)
        fv_off = moead_scalarize(self.decomposition, f_off, self.ref_dirs[N], self.ideal, nadir)
        replace_mask = moead_replace_mask(fv_off, cv_off, fv_pop, cv_pop)

        chosen = np.flatnonzero(replace_mask)
        n_replace = getattr(self, "n_replace", None)
        if n_replace is not None and len(chosen) > n_replace:
            chosen = self.random_state.choice(chosen, size=n_replace, replace=False)

        for idx in chosen:
            self.pop[N[idx]] = off_ind.copy()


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


def _extract_aligned_front(problem):
    """Extrai (front_f, front_individuals) alinhados 1-a-1 do conjunto viável não-dominado."""
    seen = set()
    good_inds = []
    good_f = []

    for ind, r in zip(problem.all_individuals, problem.all_results):
        if not (r.feasible and r.measured):
            continue
        y_act = (ind.y != 0).astype(int)
        n_eff = np.where(y_act[:, None] != 0, ind.n, 0)
        key = (tuple(y_act.tolist()), tuple(n_eff.ravel().tolist()))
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
    algorithm: str
    seed: int
    pop_size: int
    n_gen: int
    front_f: np.ndarray
    front_individuals: list
    all_results: list
    gen_summary: list = field(default_factory=list)
    runtime_s: float = 0.0

    def to_dict(self):
        return {
            "algorithm": self.algorithm,
            "seed": self.seed,
            "pop_size": self.pop_size,
            "n_gen": self.n_gen,
            "runtime_s": round(self.runtime_s, 3),
            "n_evaluations": len(self.all_results),
            "n_feasible": int(sum(r.feasible for r in self.all_results)),
            "feasibility_rate": feasibility_rate(self.all_results),
            "mean_cv": mean_cv(self.all_results),
            "front_f": self.front_f.tolist(),
            "front_genotypes": [{"y": ind.y.tolist(), "n": ind.n.tolist()} for ind in self.front_individuals],
            "gen_summary": self.gen_summary,
        }

    def save_json(self, path):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2))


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
):
    """Executa NSGA-II ou MOEA/D via pymoo e devolve OptimizationResult."""
    sp = SearchSpace.from_evaluator(ev)
    problem = BusOptProblem(ev, sp=sp, workers=workers, seed=ev.cfg.seed)

    algo_name = algo.lower().strip()
    if algo_name == "nsga2":
        algorithm = build_nsga2(sp, pop_size=pop_size, pc=pc, pm=pm, probs=probs, seed=seed)
    elif algo_name == "moead":
        algorithm = build_moead(
            sp, pop_size=pop_size, n_neighbors=n_neighbors, pc=pc, pm=pm, probs=probs, seed=seed
        )
    else:
        raise ValueError(f"Algoritmo desconhecido '{algo}': use 'nsga2' ou 'moead'")

    termination = get_termination("n_gen", n_gen)
    res = minimize(
        problem,
        algorithm,
        termination,
        seed=seed,
        return_least_infeasible=True,
        verbose=verbose,
    )

    front_f, front_inds = _extract_aligned_front(problem)

    gen_summary = []
    for g_idx, g_res in enumerate(problem.generations):
        g_good = [r for r in g_res if r.feasible and r.measured]
        gen_summary.append({
            "gen": g_idx,
            "n_eval": len(g_res),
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
    )