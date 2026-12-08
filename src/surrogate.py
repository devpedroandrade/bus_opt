"""Modelo substituto neural (ensemble de MLPRegressor do scikit-learn) e otimizadores assistidos por ele.

Entrada do substituto: vetor concatenado [y, n_eff.ravel()] (linhas ativas e frota efetiva).
Saídas preditas: (Z1_min, avg_score, coverage). O objetivo Z2 e as restrições estáticas
(R_min, R_max, headway) são exatos via ``ev.static(y, n)`` e nunca são aproximados pela rede.

Algoritmos assistidos (prefixo ``SG-``), com o mesmo substituto e o mesmo orçamento de simulações reais:

* ``sg-nsga2``: pool ampliado de filhos por cruzamento/mutação; a pré-seleção usa o ranking restrito de
  não-dominância (NSGA-II) sobre os objetivos adquiridos (LCB/UCB controlada por ``beta``);
* ``sg-moead``: pool de filhos gerado na vizinhança dos subproblemas; a pré-seleção usa os pesos, a
  vizinhança, a função escalar e a regra de substituição de Deb do MOEA/D.

Só os candidatos pré-selecionados chegam ao MATSim; a fronteira final contém apenas soluções viáveis
medidas no simulador (``measured=True``).
"""
from dataclasses import dataclass
import json
from pathlib import Path
import time
from types import SimpleNamespace
import warnings

import numpy as np
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from scipy.stats import spearmanr
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluator import G_KEYS
from individual import Individual, _split_yn, phenotype_key
from metrics import feasibility_rate, mean_cv
from operators import MUT_PROBS, SearchSpace, init_population, mutate, repair_individual, reproduce
from optimizers import (
    SG_ALGOS,
    OptimizationResult,
    _extract_aligned_front,
    moead_components,
    moead_replace_mask,
    moead_scalarize,
)
from protocol import SimLedger

TARGET_NAMES = ("z1_min", "avg_score", "coverage")


def featurize(y, n=None, mask=None, base=None):
    """Converte a matriz ``M`` (R × (1+H)), ``Individual`` ou ``(y, n)`` em vetor de features.

    Quando ``base`` é fornecido e há múltiplos ``<transitRoute>`` por itinerário físico
    (``base.K < base.R``, ex.: 1463 rotas em 13 itinerários), projeta as features por
    itinerário físico (``K * (1 + H)`` dimensões: fração ativa + frota efetiva agregada por
    faixa), evitando sobreajuste severo (``p >> n``) no comitê de MLPs.
    """
    y_raw, n_raw = _split_yn(y, n)
    y_arr = (np.asarray(y_raw) != 0).astype(float)
    n_arr = np.asarray(n_raw, dtype=float)
    if mask is not None:
        n_eff = np.where(mask, y_arr[:, None] * n_arr, 0.0)
    else:
        n_eff = y_arr[:, None] * n_arr
    if base is not None and getattr(base, "K", base.R) < base.R:
        feats = []
        for rs in base.itinerary_routes:
            feats.append(float(np.mean(y_arr[rs])))
            feats.extend(n_eff[rs].sum(axis=0).tolist())
        return np.asarray(feats, dtype=float)
    return np.concatenate([y_arr, n_eff.ravel()])


def load_dataset_jsonl(path, ref_pt_users=None, base=None, return_groups=False):
    """Carrega pares ``(X, Y)`` a partir de ``runs/dataset.jsonl`` gravado pelo Evaluator.

    * ``ref_pt_users``: denominador da cobertura relativa (``baseline.json['pt_users']``); sem ele,
      usa ``n_agents`` como fallback.
    * ``base``: instância de ``Baseline`` compatível (opcional) para projetar features por
      itinerário físico quando ``base.K < base.R``.
    * ``return_groups=True``: devolve também o vetor de grupos de fenótipo (sem semente) para
      validação cruzada sem vazamento entre sementes (``GroupKFold``).
    """
    p = Path(path)
    empty = (np.zeros((0, 0), dtype=float), np.zeros((0, 3), dtype=float))
    if not p.exists():
        return (*empty, np.zeros(0, dtype=object)) if return_groups else empty

    seen = set()
    X_rows, Y_rows, groups = [], [], []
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
        use_base = base if (base is not None and len(rec["y"]) == base.R) else None
        use_mask = use_base.mask if use_base is not None else None
        X_rows.append(featurize(rec["y"], rec["n_eff"], mask=use_mask, base=use_base))
        Y_rows.append([float(sim["avg_wait"]), float(sim["avg_score"]), cov])
        groups.append(phenotype_key(rec["y"], rec["n_eff"], mask=use_mask))

    if not X_rows:
        return (*empty, np.zeros(0, dtype=object)) if return_groups else empty
    X_arr, Y_arr = np.asarray(X_rows, dtype=float), np.asarray(Y_rows, dtype=float)
    return (X_arr, Y_arr, np.asarray(groups, dtype=object)) if return_groups else (X_arr, Y_arr)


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
        X_rows.append(featurize(ind.y, ind.n, mask=mask, base=ev.base))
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
        self._active_cols = None

    @property
    def is_fitted(self):
        return len(self.models) > 0

    def fit(self, X, Y):
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        if len(X) == 0:
            raise ValueError("Dataset vazio: não é possível treinar o modelo substituto.")

        # Em alta dimensionalidade (ex.: R=1463 rotas -> 5852 features), descarta colunas
        # constantes/fora da máscara (matematicamente neutras no StandardScaler) para acelerar o MLP.
        active = np.flatnonzero(np.std(X, axis=0) > 1e-12)
        self._active_cols = active if len(active) else np.array([0], dtype=int)
        X_sub = X[:, self._active_cols]

        self.y_scaler = StandardScaler()
        Yn = self.y_scaler.fit_transform(Y)

        rng = np.random.default_rng(self.seed)
        n = len(X_sub)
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
                pipe.fit(X_sub[idx], Yn[idx])
                self.models.append(pipe)
        return self

    def predict(self, X):
        """Devolve (mean, std) de forma (N, 3) na escala física original."""
        if not self.is_fitted:
            raise RuntimeError("Modelo substituto ainda não foi treinado.")
        X = np.atleast_2d(np.asarray(X, dtype=float))
        X_sub = X[:, self._active_cols]
        preds = np.stack(
            [self.y_scaler.inverse_transform(m.predict(X_sub)) for m in self.models],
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


def cross_validate_surrogate(X, Y, k_folds=5, seed=42, groups=None, **ensemble_kwargs):
    """Validação cruzada k-fold (ou ``GroupKFold`` quando ``groups`` é informado, evitando vazamento
    de fenótipos repetidos entre sementes) retornando R², MAE e Spearman fora da amostra."""
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    n = len(X)
    if n < 2:
        return evaluate_regression(Y, Y)

    if groups is not None:
        uniq = len(set(groups))
        if uniq >= 2:
            splitter = GroupKFold(n_splits=min(max(2, int(k_folds)), uniq)).split(X, Y, groups)
        else:
            return evaluate_regression(Y, Y)
    else:
        n_splits = min(max(2, int(k_folds)), n)
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X)

    oof_pred = np.zeros_like(Y, dtype=float)
    for f_idx, (tr_idx, val_idx) in enumerate(splitter):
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
            raw_n = np.rint(sp.n_base * rng.lognormal(0.0, sigma, size=(sp.R, sp.H))).astype(int)
            n = np.where(sp.mask, raw_n, 0)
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


def evaluate_candidates_with_surrogate(candidates, ev, surrogate, beta=0.5):
    """Objetivos adquiridos e violação prevista dos candidatos: Z1 por LCB, Z2 e restrições estáticas exatos.

    Devolve ``(F_acq, CV_pred)`` com ``F_acq`` de forma (N, 2) = (Z1 adquirido, Z2 exato).
    """
    if not candidates:
        return np.zeros((0, 2), dtype=float), np.zeros(0, dtype=float)

    mask = ev.base.mask
    ref_pt = float(ev.ref["pt_users"])
    X_feat = np.asarray([featurize(ind.y, ind.n, mask=mask, base=ev.base) for ind in candidates], dtype=float)
    mean, std = surrogate.predict(X_feat)

    z1_acq = np.maximum(0.0, mean[:, 0] - beta * std[:, 0])
    score_acq = mean[:, 1] + beta * std[:, 1]
    # Cobertura relativa (pt_users / ref_pt_users) pode exceder 1.0 se a oferta atrair mais passageiros
    cov_acq = np.maximum(0.0, mean[:, 2] + beta * std[:, 2])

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
    return F_acq, CV_pred


def rank_candidates_with_surrogate(candidates, ev, surrogate, beta=0.5):
    """Ranqueia candidatos usando Z2/restrições estáticas exatas + predição LCB do substituto."""
    if not candidates:
        return np.zeros(0, dtype=int), np.zeros((0, 2), dtype=float), np.zeros(0, dtype=float)
    F_acq, CV_pred = evaluate_candidates_with_surrogate(candidates, ev, surrogate, beta=beta)
    order = _constrained_nds_rank(F_acq, CV_pred)
    return order, F_acq, CV_pred


def replacement_gain(fv_off, cv_off, fv_pop, cv_pop):
    """Ganho relativo, em [0, 1], por vizinho que o filho substituiria pela regra de Deb do MOEA/D.

    Vizinho inviável trocado por filho viável vale 1; ganho de violação e de valor escalar são relativos
    ao vizinho. Vizinhos não substituídos valem 0, e a soma dos ganhos é o valor do candidato.
    """
    fv_off = np.asarray(fv_off, dtype=float)
    fv_pop = np.asarray(fv_pop, dtype=float)
    cv_pop = np.asarray(cv_pop, dtype=float)
    gain = np.zeros(len(fv_pop), dtype=float)
    for i in np.flatnonzero(moead_replace_mask(fv_off, cv_off, fv_pop, cv_pop)):
        if cv_off <= 0.0 and cv_pop[i] > 0.0:
            gain[i] = 1.0
        elif cv_pop[i] > 0.0:
            gain[i] = (cv_pop[i] - cv_off) / cv_pop[i]
        else:
            gain[i] = (fv_pop[i] - fv_off[i]) / max(abs(fv_pop[i]), 1e-12)
    return np.clip(gain, 0.0, 1.0)


def _pheno_key(ind, mask=None):
    """Chave de fenótipo unificada com ``individual.phenotype_key`` (considera ``mask``)."""
    return phenotype_key(ind.y, ind.n, mask=mask)


@dataclass
class SGConfig:
    """Parâmetros compartilhados pelo SG-NSGA-II e pelo SG-MOEA/D (substituto e orçamento de simulações reais)."""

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
    n_neighbors: int = 15
    prob_neighbor_mating: float = 0.9
    matsim_seed: int = None            # semente do MATSim desta execução (None: a do avaliador)

    def budget(self):
        """Devolve ``(total, inicial, por_geração)`` de simulações reais DISTINTAS (metade de ``pop_size * n_gen`` por padrão).

        "Simulação real" segue ``protocol.SimLedger``: chave (fenótipo + semente) pedida pela primeira vez
        nesta execução, haja ou não resultado no cache em disco. Candidatos estaticamente inviáveis, que
        nunca chegam ao simulador, não gastam orçamento."""
        total = self.max_evals if self.max_evals is not None else max(self.pop_size + 4, (self.pop_size * self.n_gen) // 2)
        n_init_raw = self.init_evals if self.init_evals is not None else max(self.pop_size, total // 3)
        n_init = min(int(n_init_raw), int(total))
        per_gen = (
            self.evals_per_gen
            if self.evals_per_gen is not None
            else max(2, int(np.ceil((total - n_init) / max(self.n_gen, 1))))
        )
        return total, n_init, per_gen


class _SurrogateRun:
    """Estado e etapas comuns do ciclo assistido: orçamento, simulações reais, substituto e fronteira final."""

    def __init__(self, ev, cfg, seed, workers):
        self.ev = ev
        self.cfg = cfg
        self.seed = seed
        self.workers = workers
        self.rng = np.random.default_rng(seed)
        self.sp = SearchSpace.from_evaluator(ev)
        self.total_budget, self.n_init, self.per_gen = cfg.budget()
        self.all_inds = []
        self.all_results = []
        self.gen_summary = []
        self.evaluated_keys = set()
        self.surrogate = SurrogateEnsemble(n_models=cfg.n_models, epochs=cfg.epochs, seed=seed)
        self.matsim_seed = int(ev.cfg.seed if cfg.matsim_seed is None else cfg.matsim_seed)
        self.ledger = SimLedger()          # contabilidade lógica de simulações reais (orçamento)
        self.sim_cum = []                  # n_sim acumulado DEPOIS de cada resultado de ``all_results``
        self.stop_reason = None

    @property
    def remaining(self):
        """Simulações reais ainda disponíveis (o orçamento não conta acertos de cache nem inviáveis estáticos)."""
        return self.total_budget - self.ledger.n_sim

    @property
    def pool_target(self):
        return max(self.per_gen * self.cfg.pool_multiplier, self.cfg.pop_size * 2)

    def evaluate(self, inds):
        """Simula no MATSim (ou recupera do cache) e registra indivíduos e resultados reais."""
        if not inds:
            return []
        res = self.ev.evaluate_many(inds, workers=self.workers, seed=self.matsim_seed)
        for ind, r in zip(inds, res):
            self.all_inds.append(ind.copy())
            self.all_results.append(r)
            self.evaluated_keys.add(_pheno_key(ind, self.sp.mask))
        self.sim_cum.extend(self.ledger.register(res))
        return res

    def record(self, gen, results):
        good = [r for r in results if r.feasible and r.measured]
        self.gen_summary.append({
            "gen": gen,
            "n_eval": len(results),
            "n_sim_cum": int(self.ledger.n_sim),
            "n_feasible": len(good),
            "feasibility_rate": feasibility_rate(results),
            "mean_cv": mean_cv(results),
            "min_z1": float(min(r.f[0] for r in good)) if good else None,
            "min_z2": float(min(r.f[1] for r in good)) if good else None,
        })

    def retrain(self):
        X_tr, Y_tr = extract_training_data(self.all_inds, self.all_results, self.ev)
        if len(X_tr) >= 2:
            self.surrogate.fit(X_tr, Y_tr)

    def initial_sampling(self):
        """Amostragem inicial (baseline + vizinhança + lognormal), avaliada de forma exata, e 1º treino."""
        pop_size = self.cfg.pop_size
        candidates = init_population(self.sp, max(self.n_init, pop_size), self.rng)
        candidates.extend(sample_around_baseline(self.sp, self.n_init, self.rng))
        unique, seen = [], set()
        for ind in candidates:
            k = _pheno_key(ind, self.sp.mask)
            if k not in seen:
                seen.add(k)
                unique.append(ind)
            if len(unique) >= self.n_init:
                break
        self.record(0, self.evaluate(unique))
        self.retrain()

    def add_to_pool(self, kids, pool, owners, pool_keys, owner=None):
        """Acrescenta filhos ainda não avaliados nem presentes no pool, até ``pool_target``."""
        for kid in kids:
            k = _pheno_key(kid, self.sp.mask)
            if k not in self.evaluated_keys and k not in pool_keys:
                pool_keys.add(k)
                pool.append(kid)
                owners.append(owner)
            if len(pool) >= self.pool_target:
                break

    def finish(self, algorithm, t0, return_diagnostics):
        holder = SimpleNamespace(all_individuals=self.all_inds, all_results=self.all_results)
        front_f, front_inds = _extract_aligned_front(holder)
        opt_res = OptimizationResult(
            algorithm=algorithm,
            seed=self.seed,
            pop_size=self.cfg.pop_size,
            n_gen=self.cfg.n_gen,
            front_f=front_f,
            front_individuals=front_inds,
            all_results=self.all_results,
            gen_summary=self.gen_summary,
            runtime_s=float(time.perf_counter() - t0),
            sim_cum=list(self.sim_cum),
            budget=int(self.total_budget),
            n_sim=int(self.ledger.n_sim),
            sim_cost_s=float(self.ledger.cost_s),
            stop_reason=self.stop_reason,
            matsim_seed=self.matsim_seed,
        )
        if return_diagnostics:
            X_tr, Y_tr = extract_training_data(self.all_inds, self.all_results, self.ev)
            val_metrics = cross_validate_surrogate(
                X_tr, Y_tr, k_folds=5, seed=self.seed, n_models=self.cfg.n_models, epochs=self.cfg.epochs
            )
            return opt_res, self.surrogate, val_metrics
        return opt_res


class _SGNSGA2Strategy:
    """Seleção de pais por ranking restrito de não-dominância e pré-seleção do pool por NSGA-II."""

    name = "sg-nsga2"

    def __init__(self, cfg):
        self.cfg = cfg

    def start(self, run):
        pass

    def make_pool(self, run):
        cfg, rng = self.cfg, run.rng
        F_all = np.asarray([r.f for r in run.all_results], dtype=float)
        CV_all = np.asarray([r.cv for r in run.all_results], dtype=float)
        parent_order = _constrained_nds_rank(F_all, CV_all)[: cfg.pop_size]
        parents = [run.all_inds[i] for i in parent_order]

        pool, owners, pool_keys = [], [], set()
        attempts = 0
        while len(pool) < run.pool_target and attempts < run.pool_target * 4:
            attempts += 1
            if len(parents) >= 2:
                i1, i2 = rng.choice(len(parents), size=2, replace=False)
                j1, j2 = rng.choice(len(parents), size=2, replace=False)
                kids = reproduce(
                    run.sp, parents[min(i1, i2)], parents[min(j1, j2)], rng, pm=cfg.pm, pc=cfg.pc, probs=cfg.probs
                )
            else:
                kids = sample_around_baseline(run.sp, 2, rng)
            run.add_to_pool(kids, pool, owners, pool_keys)
        return pool, owners

    def select(self, run, pool, owners, k):
        if not run.surrogate.is_fitted:
            return list(range(k))
        ranked_idx, _, _ = rank_candidates_with_surrogate(pool, run.ev, run.surrogate, beta=self.cfg.beta)
        return [int(i) for i in ranked_idx[:k]]

    def update(self, run, chosen, owners, results):
        pass


class _SGMOEADStrategy:
    """Pesos, vizinhança, função escalar e substituição de Deb do MOEA/D para pré-selecionar candidatos.

    A população do MOEA/D guarda um indivíduo REAL por subproblema (valores medidos no MATSim). Cada filho do
    pool nasce na vizinhança de um subproblema; seu valor na pré-seleção é o ganho previsto de substituição
    dos vizinhos (``replacement_gain``) com os objetivos adquiridos do substituto.
    """

    name = "sg-moead"

    def __init__(self, cfg):
        self.cfg = cfg

    def start(self, run):
        self.weights, self.neighbors, self.decomposition = moead_components(
            run.ev, run.sp, self.cfg.pop_size, self.cfg.n_neighbors
        )
        F = np.asarray([r.f for r in run.all_results], dtype=float)
        CV = np.asarray([r.cv for r in run.all_results], dtype=float)
        measured = np.asarray([r.measured for r in run.all_results], dtype=bool)
        feas_m = measured & (CV <= 1e-9)
        ref_F = F[feas_m] if feas_m.any() else (F[measured] if measured.any() else F)
        self.ideal = ref_F.min(axis=0)
        self.nadir = ref_F.max(axis=0)
        self._has_feasible_ideal = bool(feas_m.any())

        assigned = self._assign_initial(F, CV)
        self.pop_inds = [run.all_inds[i].copy() for i in assigned]
        self.pop_F = F[assigned].copy()
        self.pop_CV = CV[assigned].copy()

    def _scalar(self, F, W):
        return moead_scalarize(self.decomposition, F, W, self.ideal, self.nadir)

    def _assign_initial(self, F, CV):
        """Atribui a cada subproblema a melhor amostra inicial ainda livre (viáveis antes das inviáveis)."""
        free = list(range(len(F)))
        assigned = []
        for w in self.weights:
            cand = np.asarray(free if free else range(len(F)), dtype=int)
            fv = self._scalar(F[cand], np.repeat(w[None, :], len(cand), axis=0))
            key = np.where(CV[cand] <= 0.0, fv, fv.max() + 1.0 + CV[cand])
            j = int(cand[np.argmin(key)])
            assigned.append(j)
            if j in free:
                free.remove(j)
        return np.asarray(assigned, dtype=int)

    def make_pool(self, run):
        cfg, rng = self.cfg, run.rng
        n_sub = len(self.weights)
        visit = rng.permutation(n_sub)
        pool, owners, pool_keys = [], [], set()
        attempts = 0
        while len(pool) < run.pool_target and attempts < run.pool_target * 4:
            k = int(visit[attempts % n_sub])
            attempts += 1
            mating = self.neighbors[k] if rng.random() < cfg.prob_neighbor_mating else np.arange(n_sub)
            a, b = rng.choice(mating, size=2, replace=len(mating) < 2)
            kids = reproduce(
                run.sp, self.pop_inds[a], self.pop_inds[b], rng, pm=cfg.pm, pc=cfg.pc, probs=cfg.probs
            )
            run.add_to_pool(kids, pool, owners, pool_keys, owner=k)
        return pool, owners

    def select(self, run, pool, owners, k):
        if not run.surrogate.is_fitted:
            return list(range(k))
        F_acq, CV_pred = evaluate_candidates_with_surrogate(pool, run.ev, run.surrogate, beta=self.cfg.beta)
        value = np.zeros(len(pool), dtype=float)
        own_fv = np.zeros(len(pool), dtype=float)
        for c, sub in enumerate(owners):
            N = self.neighbors[sub]
            W = self.weights[N]
            fv_off = self._scalar(np.repeat(F_acq[c][None, :], len(N), axis=0), W)
            fv_pop = self._scalar(self.pop_F[N], W)
            value[c] = replacement_gain(fv_off, CV_pred[c], fv_pop, self.pop_CV[N]).sum()
            own_fv[c] = fv_off[0]

        order = np.lexsort((own_fv, CV_pred, -value))
        picked, used = [], set()
        for i in order:
            if owners[i] not in used:
                picked.append(int(i))
                used.add(owners[i])
            if len(picked) == k:
                return picked
        for i in order:
            if int(i) not in picked:
                picked.append(int(i))
            if len(picked) == k:
                break
        return picked

    def update(self, run, chosen, owners, results):
        """Atualiza ``ideal``/``nadir`` (preferencialmente com soluções viáveis e medidas) e a vizinhança."""
        for ind, sub, res in zip(chosen, owners, results):
            f = np.asarray(res.f, dtype=float)
            is_feas = res.cv <= 1e-9
            if res.measured and is_feas:
                if not self._has_feasible_ideal:
                    self.ideal = f.copy()
                    self.nadir = f.copy()
                    self._has_feasible_ideal = True
                else:
                    self.ideal = np.minimum(self.ideal, f)
                    self.nadir = np.maximum(self.nadir, f)
            elif res.measured and not self._has_feasible_ideal:
                self.ideal = np.minimum(self.ideal, f)
                self.nadir = np.maximum(self.nadir, f)
            N = self.neighbors[sub]
            W = self.weights[N]
            fv_pop = self._scalar(self.pop_F[N], W)
            fv_off = self._scalar(np.repeat(f[None, :], len(N), axis=0), W)
            for idx in N[moead_replace_mask(fv_off, res.cv, fv_pop, self.pop_CV[N])]:
                self.pop_inds[idx] = ind.copy()
                self.pop_F[idx] = f
                self.pop_CV[idx] = res.cv
        feas_pop = self.pop_CV <= 1e-9
        if feas_pop.any():
            self.nadir = self.pop_F[feas_pop].max(axis=0)


def _run_surrogate_assisted(ev, strategy, cfg, seed, workers, return_diagnostics):
    """Ciclo comum: amostragem inicial exata, pool de filhos, pré-seleção pelo substituto e retreino."""
    t0 = time.perf_counter()
    run = _SurrogateRun(ev, cfg, seed, workers)
    run.initial_sampling()
    strategy.start(run)

    run.stop_reason = "n_gen"
    for gen in range(1, cfg.n_gen + 1):
        if run.remaining <= 0:
            break
        pool, owners = strategy.make_pool(run)
        if not pool:
            run.stop_reason = "pool_empty"
            break
        k_select = min(run.per_gen, run.remaining, len(pool))
        picked = strategy.select(run, pool, owners, k_select)
        chosen = [pool[i] for i in picked]
        results = run.evaluate(chosen)
        strategy.update(run, chosen, [owners[i] for i in picked], results)
        run.record(gen, results)

        if gen % max(1, cfg.retrain_every) == 0 or run.remaining <= 0:
            run.retrain()

    if run.remaining <= 0:
        run.stop_reason = "budget"
    return run.finish(strategy.name, t0, return_diagnostics)


def run_sg_nsga2(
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
    matsim_seed=None,
):
    """Executa o NSGA-II assistido por modelo substituto (SG-NSGA-II).

    Usa orçamento reduzido de simulações reais (por padrão metade de ``pop_size * n_gen``),
    ranqueando um pool maior de filhos pelo ensemble neural e simulando apenas os melhores.
    ``matsim_seed``: semente do MATSim desta execução (padrão: a do avaliador).
    """
    cfg = SGConfig(
        pop_size=pop_size, n_gen=n_gen, max_evals=max_evals, init_evals=init_evals, evals_per_gen=evals_per_gen,
        pool_multiplier=pool_multiplier, retrain_every=retrain_every, beta=beta, n_models=n_models,
        epochs=epochs, pc=pc, pm=pm, probs=probs, matsim_seed=matsim_seed,
    )
    return _run_surrogate_assisted(ev, _SGNSGA2Strategy(cfg), cfg, seed, workers, return_diagnostics)


def run_sg_moead(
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
    n_neighbors=15,
    prob_neighbor_mating=0.9,
    return_diagnostics=False,
    matsim_seed=None,
):
    """Executa o MOEA/D assistido por modelo substituto (SG-MOEA/D).

    Mesmo substituto, mesma aquisição (``beta``) e mesmo orçamento de simulações reais do SG-NSGA-II; a
    pré-seleção do pool usa pesos, vizinhança, função escalar e substituição de Deb do MOEA/D.
    """
    cfg = SGConfig(
        pop_size=pop_size, n_gen=n_gen, max_evals=max_evals, init_evals=init_evals, evals_per_gen=evals_per_gen,
        pool_multiplier=pool_multiplier, retrain_every=retrain_every, beta=beta, n_models=n_models,
        epochs=epochs, pc=pc, pm=pm, probs=probs, n_neighbors=n_neighbors,
        prob_neighbor_mating=prob_neighbor_mating, matsim_seed=matsim_seed,
    )
    return _run_surrogate_assisted(ev, _SGMOEADStrategy(cfg), cfg, seed, workers, return_diagnostics)


SG_RUNNERS = {"sg-nsga2": run_sg_nsga2, "sg-moead": run_sg_moead}


def run_sg_algorithm(ev, algo, **kwargs):
    """Despacha para ``run_sg_nsga2`` ou ``run_sg_moead`` a partir do id do algoritmo."""
    key = str(algo).lower().strip()
    if key not in SG_RUNNERS:
        raise ValueError(f"Algoritmo assistido desconhecido '{algo}': use {' ou '.join(repr(a) for a in SG_ALGOS)}")
    return SG_RUNNERS[key](ev, **kwargs)
