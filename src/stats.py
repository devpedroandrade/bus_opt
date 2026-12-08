"""Inferência estatística para a comparação entre algoritmos (item 5 da auditoria).

Antes só havia média ± DP de uma única semente. Aqui:

* ``summarize``: n, média, DP, mediana, quartis e IC bootstrap da mediana (HV e IGD não são normais);
* ``mann_whitney`` (amostras independentes) e ``wilcoxon_paired`` (pareado por semente);
* ``a12``: tamanho de efeito de Vargha–Delaney, P(A melhor que B) + 0,5 P(empate);
* ``holm``: correção de Holm–Bonferroni para o conjunto de comparações par a par;
* ``compare_algorithms``: todos os pares de algoritmos para uma métrica, já corrigidos.

``min_p_exact`` mostra o menor p-valor que um teste de Mann–Whitney bilateral exato PODE produzir com
n e m execuções (2 / C(n+m, n), sem empates): com 3 sementes por algoritmo ele é 0,1, ou seja, nenhum
resultado pode ser significativo a 5%. É por isso que a auditoria pede >= 20 sementes.
"""
from itertools import combinations
from math import comb

import numpy as np
from scipy import stats as sps


def a12(x, y):
    """Vargha–Delaney A12 = P(X > Y) + 0,5 P(X = Y), de 0 a 1. Para X melhor que Y com menor-é-melhor, passe -x, -y."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if not len(x) or not len(y):
        return float("nan")
    gt = int((x[:, None] > y[None, :]).sum())
    eq = int((x[:, None] == y[None, :]).sum())
    return (gt + 0.5 * eq) / (len(x) * len(y))


def paired_win_prob(x, y):
    """Probabilidade pareada de vitória ``P(X_i > Y_i) + 0.5 * P(X_i == Y_i)`` sobre pares alinhados.

    Usada como tamanho de efeito coerente com o Wilcoxon pareado sob números aleatórios comuns (CRN),
    onde o A12 não-pareado pode subestimar ganhos consistentes em 100% das sementes.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) != len(y):
        raise ValueError("paired_win_prob exige amostras pareadas do mesmo tamanho")
    if not len(x):
        return float("nan")
    return float((np.sum(x > y) + 0.5 * np.sum(x == y)) / len(x))


def a12_label(a):
    """Rótulo de Vargha–Delaney (2000) para |A12 - 0,5|: < 0,06 desprezível, < 0,14 pequeno, < 0,21 médio, senão grande."""
    if a is None or np.isnan(a):
        return "n/d"
    d = abs(a - 0.5)
    return "desprezível" if d < 0.06 else "pequeno" if d < 0.14 else "médio" if d < 0.21 else "grande"


def min_p_exact(n, m):
    """Menor p-valor bilateral possível do Mann–Whitney exato com n e m execuções (sem empates)."""
    return min(1.0, 2.0 / comb(int(n) + int(m), int(n))) if n and m else float("nan")


def mann_whitney(x, y):
    """p-valor bilateral do Mann–Whitney U. Amostras todas iguais -> p = 1 (o scipy devolve NaN)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if not len(x) or not len(y):
        return float("nan")
    if np.ptp(np.concatenate([x, y])) == 0:
        return 1.0
    return float(sps.mannwhitneyu(x, y, alternative="two-sided").pvalue)


def wilcoxon_paired(x, y):
    """p-valor bilateral do Wilcoxon de postos sinalizados (pares por semente). Diferenças todas nulas -> p = 1."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) != len(y):
        raise ValueError("wilcoxon_paired exige amostras pareadas do mesmo tamanho")
    if len(x) < 1 or not np.any(x != y):
        return 1.0 if len(x) else float("nan")
    return float(sps.wilcoxon(x, y, alternative="two-sided").pvalue)


def holm(pvals):
    """Ajuste de Holm–Bonferroni (controla a taxa de erro por família). NaN fica NaN e não conta na família."""
    p = np.asarray(pvals, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    if not len(ok):
        return out
    order = ok[np.argsort(p[ok])]
    m, running = len(order), 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        out[idx] = min(1.0, running)
    return out


def bootstrap_ci(x, stat=np.median, n_boot=5000, alpha=0.05, seed=0):
    """IC percentil por bootstrap de ``stat(x)``. Com menos de 2 pontos devolve (nan, nan)."""
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(int(n_boot), len(x)))
    vals = np.apply_along_axis(stat, 1, x[idx])
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def summarize(x, seed=0):
    """n, média, DP (ddof=1), mediana, Q1, Q3 e IC 95% bootstrap da mediana, ignorando não finitos."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        nan = float("nan")
        return dict(n=0, mean=nan, std=nan, median=nan, q1=nan, q3=nan, ci_lo=nan, ci_hi=nan)
    lo, hi = bootstrap_ci(x, seed=seed)
    return dict(n=int(len(x)), mean=float(x.mean()), std=float(x.std(ddof=1)) if len(x) > 1 else 0.0,
                median=float(np.median(x)), q1=float(np.percentile(x, 25)), q3=float(np.percentile(x, 75)),
                ci_lo=lo, ci_hi=hi)


def compare_algorithms(samples, higher_is_better=True, paired=False, alpha=0.05, order=None):
    """Compara todos os pares de algoritmos para UMA métrica, com correção de Holm.

    ``samples``: ``{algoritmo: {semente: valor}}``. ``paired=True`` usa o Wilcoxon sobre as sementes em
    comum (válido porque, numa mesma semente, todos os algoritmos veem a mesma semente do MATSim);
    caso contrário, Mann–Whitney. Valores não finitos são descartados (no pareado, o par inteiro).

    Cada linha: a, b, n_a, n_b, mediana de cada um, ``a12`` (probabilidade de A ser MELHOR que B, já
    considerando o sentido da métrica), ``efeito``, ``teste``, ``p``, ``p_holm``, ``min_p`` (o menor
    p possível com esses tamanhos), ``significativo`` (p_holm < alpha) e ``melhor`` ('a', 'b' ou '').
    """
    algos = list(order) if order else list(samples)
    algos = [a for a in algos if a in samples]
    rows = []
    for a, b in combinations(algos, 2):
        sa, sb = samples[a], samples[b]
        if paired:
            seeds = sorted(set(sa) & set(sb), key=str)
            pairs = [(float(sa[s]), float(sb[s])) for s in seeds if np.isfinite(sa[s]) and np.isfinite(sb[s])]
            xa = np.asarray([p[0] for p in pairs], dtype=float)
            xb = np.asarray([p[1] for p in pairs], dtype=float)
            p = wilcoxon_paired(xa, xb) if len(pairs) else float("nan")
            test = "Wilcoxon (pareado)"
            # menor p do Wilcoxon exato bilateral considera apenas diferenças não-nulas (zero_method="wilcox")
            n_nonzero = int(np.count_nonzero(xa != xb))
            min_p = (min(1.0, 2.0 / 2 ** n_nonzero) if n_nonzero else 1.0) if len(pairs) else float("nan")
            sign = 1.0 if higher_is_better else -1.0
            eff = paired_win_prob(sign * xa, sign * xb)
        else:
            xa = np.asarray([v for v in sa.values() if np.isfinite(v)], dtype=float)
            xb = np.asarray([v for v in sb.values() if np.isfinite(v)], dtype=float)
            p = mann_whitney(xa, xb)
            test = "Mann–Whitney U"
            min_p = min_p_exact(len(xa), len(xb))
            sign = 1.0 if higher_is_better else -1.0
            eff = a12(sign * xa, sign * xb)
        rows.append(dict(a=a, b=b, n_a=int(len(xa)), n_b=int(len(xb)),
                         median_a=float(np.median(xa)) if len(xa) else float("nan"),
                         median_b=float(np.median(xb)) if len(xb) else float("nan"),
                         a12=eff, efeito=a12_label(eff), teste=test, p=p, min_p=min_p))
    adj = holm([r["p"] for r in rows])
    for r, pa in zip(rows, adj):
        r["p_holm"] = float(pa)
        r["significativo"] = bool(not np.isnan(pa) and pa < alpha)
        r["melhor"] = ("a" if r["a12"] > 0.5 else "b" if r["a12"] < 0.5 else "") if r["significativo"] else ""
    return rows
