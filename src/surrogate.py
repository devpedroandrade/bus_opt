"""Modelo substituto neural (ensemble de MLPRegressor do scikit-learn) e otimizador SAEA.

Entrada do substituto: vetor concatenado [y, n_eff.ravel()] (linhas ativas e frota efetiva).
Saídas preditas: (Z1_min, avg_score, coverage). O objetivo Z2 e as restrições estáticas
(R_min, R_max, headway) são exatos via ``ev.static(y, n)`` e nunca são aproximados pela rede.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import warnings

import numpy as np
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from scipy.stats import spearmanr
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluator import G_KEYS
from individual import Individual
from metrics import feasibility_rate, mean_cv
from operators import MUT_PROBS, SearchSpace, init_population, mutate, repair_individual, reproduce
from optimizers import OptimizationResult

TARGET_NAMES = ("z1_min", "avg_score", "coverage")


def featurize(y, n, mask=None):
    """Converte (y, n) no vetor de características [y, n_eff.ravel()]."""
    y_arr = (np.asarray(y) != 0).astype(float)
    n_arr = np.asarray(n, dtype=float)
    if mask is not None:
        n_eff = np.where(mask, y_arr[:, None] * n_arr, 0.0)
    else:
        n_eff = y_arr[:, None] * n_arr
    return np.concatenate([y_arr, n_eff.ravel()])


def load_dataset_jsonl(path, ref_pt_users=None):
    """Carrega pares (X, Y) a partir de ``runs/dataset.jsonl`` gravado pelo Evaluator."""
    p = Path(path)
    if not p.exists():
        return np.zeros((0, 0), dtype=float), np.zeros((0, 3), dtype=float)

    seen = set()
    X_rows, Y_rows = [], []
    for raw in p.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        rec = json.loads(raw)
        sim = rec.get("sim") or {}
        if "avg_wait" not in sim or "avg_score" not in sim or "pt_users" not in sim:
            continue
        dedup_key = (rec.get("key"), rec.get("seed"))
        if dedup_key[0] is not None and dedup_key in seen:
            continue
        seen.add(dedup_key)

        denom = float(ref_pt_users) if ref_pt_users else float(max(sim.get("n_agents") or 1, 1))
        cov = float(sim["pt_users"]) / max(denom, 1.0)
        X_rows.append(featurize(rec["y"], rec["n_eff"]))
        Y_rows.append([float(sim["avg_wait"]), float(sim["avg_score"]), cov])

    if not X_rows:
        return np.zeros((0, 0), dtype=float), np.zeros((0, 3), dtype=float)
    return np.asarray(X_rows, dtype=float), np.asarray(Y_rows, dtype=float)


def extract_training_data(individuals, results, ev):
    """Extrai (X, Y) apenas das avaliações reais (``measured=True``)."""
    ref_pt = max(float(ev.ref["pt_users"]), 1.0)
    mask = ev.base.mask
    X_rows, Y_rows = [], []
    for ind, res in zip(individuals, results):
        if not res.measured:
            continue
        sim = res.metrics or {}
        cov = float(sim.get("pt_users", ref_pt)) / ref_pt
        score = float(sim.get("avg_score", ev.ref["score"]))
        X_rows.append(featurize(ind.y, ind.n, mask=mask))
        Y_rows.append([float(res.f[0]), score, cov])

    if not X_rows:
        return np.zeros((0, 0), dtype=float), np.zeros((0, 3), dtype=float)
    return np.asarray(X_rows, dtype=float), np.asarray(Y_rows, dtype=float)


class SurrogateEnsemble:
    """Ensemble de ``MLPRegressor`` (scikit-learn) para predizer (Z1, avg_score, coverage) com incerteza."""

    def __init__(self, n_models=5, hidden_sizes=(32, 16), lr=1e-2, alpha=1e-2, epochs=250, seed=42):
        self.n_models = int(n_models)
        self.hidden_sizes = tuple(hidden_sizes)
        self.lr = float(lr)
        self.alpha = float(alpha)
        self.epochs = int(epochs)
        self.seed = seed
        self.models = []
        self.y_scaler = None

    @property
    def is_fitted(self):
        return len(self.models) > 0

    def fit(self, X, Y):
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        if len(X) == 0:
            raise ValueError("Dataset vazio: não é possível treinar o modelo substituto.")

        self.y_scaler = StandardScaler()
        Yn = self.y_scaler.fit_transform(Y)

        rng = np.random.default_rng(self.seed)
        n = len(X)
        self.models = []

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            for _ in range(self.n_models):
                idx = rng.choice(n, size=n, replace=True) if n >= 8 else np.arange(n)
                rs = int(rng.integers(0, 2**31 - 1))
                pipe = make_pipeline(
                    StandardScaler(),
                    MLPRegressor(
                        hidden_layer_sizes=self.hidden_sizes,
                        activation="tanh",
                        solver="adam",
                        alpha=self.alpha,
                        learning_rate_init=self.lr,
                        max_iter=self.epochs,
                        random_state=rs,
                    ),
                )
                pipe.fit(X[idx], Yn[idx])
                self.models.append(pipe)
        return self

    def predict(self, X):
        """Devolve (mean, std) de forma (N, 3) na escala física original."""
        if not self.is_fitted:
            raise RuntimeError("Modelo substituto ainda não foi treinado.")
        X = np.atleast_2d(np.asarray(X, dtype=float))
        preds = np.stack(
            [self.y_scaler.inverse_transform(m.predict(X)) for m in self.models],
            axis=0,
        )
        return preds.mean(axis=0), preds.std(axis=0)


def _safe_spearman(y_true, y_pred):
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if len(yt) < 2:
        return 0.0
    if np.std(yt) < 1e-12 and np.std(yp) < 1e-12:
        return 1.0 if np.allclose(yt, yp, atol=1e-6) else 0.0
    if np.std(yt) < 1e-12 or np.std(yp) < 1e-12:
        return 0.0
    res = spearmanr(yt, yp)
    val = float(res.statistic if hasattr(res, "statistic") else res[0])
    return 0.0 if np.isnan(val) else val


def evaluate_regression(Y_true, Y_pred):
    """Calcula R², MAE e correlação de Spearman por alvo e médias globais."""
    Yt = np.asarray(Y_true, dtype=float)
    Yp = np.asarray(Y_pred, dtype=float)
    metrics = {}
    r2s, maes, rhos = [], [], []
    for j, name in enumerate(TARGET_NAMES):
        yt, yp = Yt[:, j], Yp[:, j]
        mae = float(mean_absolute_error(yt, yp))
        if np.std(yt) < 1e-12:
            r2 = 1.0 if np.allclose(yt, yp, atol=1e-6) else 0.0
        else:
            r2 = float(r2_score(yt, yp))
        rho = _safe_spearman(yt, yp)
        metrics[name] = {"r2": r2, "mae": mae, "spearman": rho}
        r2s.append(r2)
        maes.append(mae)
        rhos.append(rho)
    metrics["mean_r2"] = float(np.mean(r2s))
    metrics["mean_mae"] = float(np.mean(maes))
    metrics["mean_spearman"] = float(np.mean(rhos))
    return metrics


def cross_validate_surrogate(X, Y, k_folds=5, seed=42, **ensemble_kwargs):
    """Validação cruzada k-fold retornando R², MAE e Spearman fora da amostra."""
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    n = len(X)
    if n < 2:
        return evaluate_regression(Y, Y)

    n_splits = min(max(2, int(k_folds)), n)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_pred = np.zeros_like(Y, dtype=float)

    for f_idx, (tr_idx, val_idx) in enumerate(kf.split(X)):
        model = SurrogateEnsemble(seed=seed + f_idx + 1, **ensemble_kwargs)
        model.fit(X[tr_idx], Y[tr_idx])
        oof_pred[val_idx], _ = model.predict(X[val_idx])
    return evaluate_regression(Y, oof_pred)


def sample_around_baseline(sp, n_samples, rng, max_steps=3, sigma=0.20):
    """Gera amostras extras concentradas ao redor da baseline (reparadas)."""
    rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    out = []
    for i in range(n_samples):
        if i % 4 != 3:
            ind = sp.baseline()
            steps = int(rng.integers(1, max_steps + 1))
            for _ in range(steps):
                ind, _ = mutate(sp, ind, rng, pm=1.0)
            out.append(repair_individual(sp, ind, rng))
        else:
            y = sp.y0.copy()
            n = np.rint(sp.n_base * rng.lognormal(0.0, sigma, size=(sp.L, sp.H))).astype(int)
            out.append(repair_individual(sp, Individual(y, n), rng))
    return out


def _crowding_distance(F):
    n, m = F.shape
    if n <= 2:
        return np.full(n, np.inf)
    dist = np.zeros(n, dtype=float)
    for j in range(m):
        order = np.argsort(F[:, j])
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        span = F[order[-1], j] - F[order[0], j]
        if span <= 1e-12:
            continue
        dist[order[1:-1]] += (F[order[2:], j] - F[order[:-2], j]) / span
    return dist


def _constrained_nds_rank(F, CV):
    """Ordena índices por dominância restrita de Deb + crowding distance."""
    F = np.asarray(F, dtype=float)
    CV = np.asarray(CV, dtype=float)
    feas_idx = np.flatnonzero(CV <= 0.0)
    infeas_idx = np.flatnonzero(CV > 0.0)

    ranked = []
    if len(feas_idx) > 0:
        fronts = NonDominatedSorting().do(F[feas_idx])
        for front in fronts:
            cd = _crowding_distance(F[feas_idx[front]])
            order = np.argsort(-cd)
            ranked.extend(feas_idx[front[order]].tolist())

    if len(infeas_idx) > 0:
        order = np.argsort(CV[infeas_idx])
        ranked.extend(infeas_idx[order].tolist())

    return np.asarray(ranked, dtype=int)


def rank_candidates_with_surrogate(candidates, ev, surrogate, beta=0.5):
    """Ranqueia candidatos usando Z2/restrições estáticas exatas + predição LCB do substituto."""
    if not candidates:
        return np.zeros(0, dtype=int), np.zeros((0, 2), dtype=float), np.zeros(0, dtype=float)

    mask = ev.base.mask
    ref_pt = float(ev.ref["pt_users"])
    X_feat = np.asarray([featurize(ind.y, ind.n, mask=mask) for ind in candidates], dtype=float)
    mean, std = surrogate.predict(X_feat)

    z1_acq = np.maximum(0.0, mean[:, 0] - beta * std[:, 0])
    score_acq = mean[:, 1] + beta * std[:, 1]
    cov_acq = np.clip(mean[:, 2] + beta * std[:, 2], 0.0, 1.0)

    F_acq = np.zeros((len(candidates), 2), dtype=float)
    CV_pred = np.zeros(len(candidates), dtype=float)
    for i, ind in enumerate(candidates):
        st = ev.static(ind.y, ind.n)
        g_st = ev.static_constraints(st)
        sim_pred = {
            "pt_users": float(cov_acq[i] * ref_pt),
            "avg_score": float(score_acq[i]),
            "max_load_ratio": 0.0,
        }
        g_sim = ev.sim_constraints(sim_pred)
        g_all = {**g_st, **g_sim}
        g_vec = np.asarray([g_all[k] for k in G_KEYS], dtype=float)
        F_acq[i] = [z1_acq[i], float(st["z2_km"])]
        CV_pred[i] = float(np.sum(np.maximum(0.0, g_vec)))

    order = _constrained_nds_rank(F_acq, CV_pred)
    return order, F_acq, CV_pred


def _pheno_key(ind):
    y_act = (ind.y != 0).astype(int)
    n_eff = np.where(y_act[:, None] != 0, ind.n, 0)
    return (tuple(y_act.tolist()), tuple(n_eff.ravel().tolist()))


@dataclass
class SAEAConfig:
    pop_size: int = 20
    n_gen: int = 10
    max_evals: int = None
    init_evals: int = None
    evals_per_gen: int = None
    pool_multiplier: int = 4
    retrain_every: int = 2
    beta: float = 0.5
    n_models: int = 5
    epochs: int = 250
    pc: float = 0.9
    pm: float = 0.2
    probs: tuple = MUT_PROBS


def run_saea(
    ev,
    pop_size=20,
    n_gen=10,
    seed=42,
    workers=1,
    pc=0.9,
    pm=0.2,
    probs=MUT_PROBS,
    max_evals=None,
    init_evals=None,
    evals_per_gen=None,
    pool_multiplier=4,
    retrain_every=2,
    beta=0.5,
    n_models=5,
    epochs=250,
    return_diagnostics=False,
):
    """Executa o Algoritmo Evolucionário Assistido por Modelo Substituto (SAEA).

    Usa orçamento reduzido de simulações reais (por padrão metade de ``pop_size * n_gen``),
    ranqueando um pool maior de filhos pelo ensemble neural e simulando apenas os melhores.
    """
    import time
    from optimizers import _extract_aligned_front

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    sp = SearchSpace.from_evaluator(ev)

    total_budget = max_evals if max_evals is not None else max(pop_size + 4, (pop_size * n_gen) // 2)
    n_init = init_evals if init_evals is not None else min(max(pop_size, total_budget // 3), total_budget)
    per_gen = (
        evals_per_gen
        if evals_per_gen is not None
        else max(2, int(np.ceil((total_budget - n_init) / max(n_gen, 1))))
    )

    all_inds = []
    all_results = []
    gen_summary = []
    evaluated_keys = set()

    def _eval_batch(inds):
        if not inds:
            return []
        res = ev.evaluate_many(inds, workers=workers, seed=ev.cfg.seed)
        for ind, r in zip(inds, res):
            all_inds.append(ind.copy())
            all_results.append(r)
            evaluated_keys.add(_pheno_key(ind))
        return res

    # 1. Amostragem inicial (baseline + vizinhança + lognormal)
    init_candidates = init_population(sp, max(n_init, pop_size), rng)
    init_candidates.extend(sample_around_baseline(sp, n_init, rng))
    unique_init = []
    seen_init = set()
    for ind in init_candidates:
        k = _pheno_key(ind)
        if k not in seen_init:
            seen_init.add(k)
            unique_init.append(ind)
        if len(unique_init) >= n_init:
            break

    g0_res = _eval_batch(unique_init)
    g0_good = [r for r in g0_res if r.feasible and r.measured]
    gen_summary.append({
        "gen": 0,
        "n_eval": len(g0_res),
        "n_feasible": len(g0_good),
        "feasibility_rate": feasibility_rate(g0_res),
        "mean_cv": mean_cv(g0_res),
        "min_z1": float(min(r.f[0] for r in g0_good)) if g0_good else None,
        "min_z2": float(min(r.f[1] for r in g0_good)) if g0_good else None,
    })

    surrogate = SurrogateEnsemble(n_models=n_models, epochs=epochs, seed=seed)
    X_tr, Y_tr = extract_training_data(all_inds, all_results, ev)
    if len(X_tr) >= 2:
        surrogate.fit(X_tr, Y_tr)

    # 2. Ciclo evolutivo assistido pelo substituto
    for gen in range(1, n_gen + 1):
        rem_budget = total_budget - len(all_results)
        if rem_budget <= 0:
            break

        F_all = np.asarray([r.f for r in all_results], dtype=float)
        CV_all = np.asarray([r.cv for r in all_results], dtype=float)
        parent_order = _constrained_nds_rank(F_all, CV_all)[:pop_size]
        parents = [all_inds[i] for i in parent_order]
        parent_rank = {idx: pos for pos, idx in enumerate(range(len(parents)))}

        pool_target = max(per_gen * pool_multiplier, pop_size * 2)
        pool = []
        pool_keys = set()
        attempts = 0
        while len(pool) < pool_target and attempts < pool_target * 4:
            attempts += 1
            if len(parents) >= 2:
                i1, i2 = rng.choice(len(parents), size=2, replace=False)
                j1, j2 = rng.choice(len(parents), size=2, replace=False)
                p1 = parents[i1 if parent_rank[i1] < parent_rank[i2] else i2]
                p2 = parents[j1 if parent_rank[j1] < parent_rank[j2] else j2]
                kids = reproduce(sp, p1, p2, rng, pm=pm, pc=pc, probs=probs)
            else:
                kids = sample_around_baseline(sp, 2, rng)

            for kid in kids:
                k = _pheno_key(kid)
                if k not in evaluated_keys and k not in pool_keys:
                    pool_keys.add(k)
                    pool.append(kid)
                if len(pool) >= pool_target:
                    break

        if not pool:
            break

        k_select = min(per_gen, rem_budget, len(pool))
        if surrogate.is_fitted:
            ranked_idx, _, _ = rank_candidates_with_surrogate(pool, ev, surrogate, beta=beta)
            chosen = [pool[i] for i in ranked_idx[:k_select]]
        else:
            chosen = pool[:k_select]

        g_res = _eval_batch(chosen)
        g_good = [r for r in g_res if r.feasible and r.measured]
        gen_summary.append({
            "gen": gen,
            "n_eval": len(g_res),
            "n_feasible": len(g_good),
            "feasibility_rate": feasibility_rate(g_res),
            "mean_cv": mean_cv(g_res),
            "min_z1": float(min(r.f[0] for r in g_good)) if g_good else None,
            "min_z2": float(min(r.f[1] for r in g_good)) if g_good else None,
        })

        if gen % max(1, retrain_every) == 0 or len(all_results) >= total_budget:
            X_tr, Y_tr = extract_training_data(all_inds, all_results, ev)
            if len(X_tr) >= 2:
                surrogate.fit(X_tr, Y_tr)

    # 3. Extração da fronteira exclusivamente dos pontos reais viáveis não-dominados
    class _Holder:
        pass

    holder = _Holder()
    holder.all_individuals = all_inds
    holder.all_results = all_results
    front_f, front_inds = _extract_aligned_front(holder)

    runtime_s = float(time.perf_counter() - t0)
    opt_res = OptimizationResult(
        algorithm="saea",
        seed=seed,
        pop_size=pop_size,
        n_gen=n_gen,
        front_f=front_f,
        front_individuals=front_inds,
        all_results=all_results,
        gen_summary=gen_summary,
        runtime_s=runtime_s,
    )
    if return_diagnostics:
        X_tr, Y_tr = extract_training_data(all_inds, all_results, ev)
        val_metrics = cross_validate_surrogate(X_tr, Y_tr, k_folds=5, seed=seed, n_models=n_models, epochs=epochs)
        return opt_res, surrogate, val_metrics
    return opt_res