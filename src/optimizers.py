"""Integração dos algoritmos NSGA-II e MOEA/D (pymoo) com o Evaluator e operadores do bus_opt."""
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Optional

import numpy as np
from pymoo.algorithms.moo.moead import MOEAD
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation
from pymoo.core.problem import Problem
from pymoo.core.repair import Repair
from pymoo.core.sampling import Sampling
from pymoo.optimize import minimize
from pymoo.termination import get_termination
from pymoo.util.ref_dirs import get_reference_directions

from individual import Individual
from metrics import feasibility_rate, mean_cv, pareto_front
from operators import MUT_PROBS, SearchSpace, crossover, init_population, mutate, repair


def _extract_rng(kwargs, fallback=None):
    rs = kwargs.get("random_state")
    if isinstance(rs, np.random.Generator):
        return rs
    if rs is not None and hasattr(rs, "integers"):
        return np.random.default_rng(int(rs.integers(0, 2**32 - 1)))
    if rs is not None and hasattr(rs, "randint"):
        return np.random.default_rng(int(rs.randint(0, 2**32 - 1)))
    return fallback if isinstance(fallback, np.random.Generator) else np.random.default_rng(fallback)


class BusOptProblem(Problem):
    """Problema bi-objetivo (Z1, Z2) com 6 restrições normalizadas g_i <= 0 avaliado em lote."""

    def __init__(self, ev, sp=None, workers=1, seed=None):
        self.ev = ev
        self.sp = SearchSpace.from_evaluator(ev) if sp is None else sp
        self.workers = workers
        self.seed = ev.cfg.seed if seed is None else seed
        self.all_results = []
        self.generations = []

        L, H = self.sp.L, self.sp.H
        xl = np.concatenate([np.zeros(L, dtype=int), np.maximum(self.sp.n_min, 1).ravel()])
        xu = np.concatenate([np.ones(L, dtype=int), np.repeat(self.sp.n_max, H)])
        super().__init__(n_var=L + L * H, n_obj=2, n_ieq_constr=6, xl=xl, xu=xu, vtype=int)

    def _evaluate(self, X, out, *args, **kwargs):
        inds = [Individual.from_vector(row, self.sp.L, self.sp.H) for row in X]
        results = self.ev.evaluate_many(inds, workers=self.workers, seed=self.seed)
        self.all_results.extend(results)
        self.generations.append(results)
        out["F"] = np.array([r.f for r in results], dtype=float)
        out["G"] = np.array([r.g_vector() for r in results], dtype=float)


class BusSampling(Sampling):
    """Amostragem inicial centrada na baseline e reparada (operators.init_population)."""

    def __init__(self, sp, light_frac=0.3, max_light=3, sigma=0.35, p_active=0.9):
        super().__init__()
        self.sp = sp
        self.light_frac = light_frac
        self.max_light = max_light
        self.sigma = sigma
        self.p_active = p_active

    def _do(self, problem, n_samples, **kwargs):
        rng = _extract_rng(kwargs)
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

    def __init__(self, sp, prob=0.9):
        super().__init__(n_parents=2, n_offsprings=2, prob=prob)
        self.sp = sp

    def _do(self, problem, X, **kwargs):
        rng = _extract_rng(kwargs)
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

    def __init__(self, sp, pm=0.2, probs=MUT_PROBS):
        super().__init__(prob=1.0)
        self.sp = sp
        self.pm = pm
        self.probs = probs

    def _do(self, problem, X, **kwargs):
        rng = _extract_rng(kwargs)
        Y = np.empty_like(X, dtype=int)
        for i, row in enumerate(X):
            ind = Individual.from_vector(row, self.sp.L, self.sp.H)
            mutated, _ = mutate(self.sp, ind, rng, pm=self.pm, probs=self.probs)
            Y[i] = mutated.to_vector()
        return Y


class BusRepair(Repair):
    """Reparo estático de limites de frota e linhas ativas (operators.repair)."""

    def __init__(self, sp):
        super().__init__()
        self.sp = sp

    def _do(self, problem, X, **kwargs):
        rng = _extract_rng(kwargs)
        Y = np.empty_like(X, dtype=int)
        for i, row in enumerate(X):
            ind = Individual.from_vector(row, self.sp.L, self.sp.H)
            y_rep, n_rep = repair(self.sp, ind.y, ind.n, rng)
            Y[i] = Individual(y_rep, n_rep).to_vector()
        return Y


def build_nsga2(sp, pop_size=40, pc=0.9, pm=0.2, probs=MUT_PROBS, eliminate_duplicates=True):
    """Constrói instância do NSGA-II configurada com os operadores do domínio."""
    return NSGA2(
        pop_size=pop_size,
        sampling=BusSampling(sp),
        crossover=BusCrossover(sp, prob=pc),
        mutation=BusMutation(sp, pm=pm, probs=probs),
        repair=BusRepair(sp),
        eliminate_duplicates=eliminate_duplicates,
    )


def build_moead(sp, pop_size=40, n_neighbors=15, prob_neighbor_mating=0.9, pc=0.9, pm=0.2, probs=MUT_PROBS):
    """Constrói instância do MOEA/D com direções uniformes para 2 objetivos."""
    n_partitions = max(1, pop_size - 1)
    ref_dirs = get_reference_directions("uniform", 2, n_partitions=n_partitions)
    neighbors = min(n_neighbors, len(ref_dirs))
    return MOEAD(
        ref_dirs=ref_dirs,
        n_neighbors=neighbors,
        prob_neighbor_mating=prob_neighbor_mating,
        sampling=BusSampling(sp),
        crossover=BusCrossover(sp, prob=pc),
        mutation=BusMutation(sp, pm=pm, probs=probs),
        repair=BusRepair(sp),
    )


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
        algorithm = build_nsga2(sp, pop_size=pop_size, pc=pc, pm=pm, probs=probs)
    elif algo_name == "moead":
        algorithm = build_moead(sp, pop_size=pop_size, n_neighbors=n_neighbors, pc=pc, pm=pm, probs=probs)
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

    good = [r for r in problem.all_results if r.feasible and r.measured]
    if good:
        F_good = np.array([r.f for r in good], dtype=float)
        front_f = pareto_front(F_good)
        X_arr = np.atleast_2d(res.X) if res.X is not None else np.zeros((0, problem.n_var), dtype=int)
        front_inds = [Individual.from_vector(row, sp.L, sp.H) for row in X_arr]
    else:
        front_f = np.zeros((0, 2), dtype=float)
        X_arr = np.atleast_2d(res.X) if res.X is not None else np.zeros((0, problem.n_var), dtype=int)
        front_inds = [Individual.from_vector(row, sp.L, sp.H) for row in X_arr]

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