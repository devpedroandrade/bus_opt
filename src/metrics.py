"""Métricas de qualidade da fronteira de Pareto (Figura 1 do artigo): HV, IGD, Feasibility Rate e CV.

Todas assumem MINIMIZAÇÃO de (Z1, Z2). Para comparar algoritmos use SEMPRE a mesma normalização e o mesmo
ponto de referência do HV, e que eles NÃO dependam de quem está sendo comparado: use a referência FIXA de
``protocol.ReferenceSpec`` (limites analíticos gravados em ``reference.json``), não a união das fronteiras do
conjunto em análise (referência móvel: o HV de um algoritmo mudava quando outro entrava na comparação).
As funções aqui são genéricas; quem decide ``ideal``/``nadir``/``ref_front`` é o chamador.
"""
import numpy as np


def nondominated(F):
    """Máscara das linhas de F não dominadas (a domina b se a <= b em tudo e a < b em algo)."""
    F = np.asarray(F, float)
    keep = np.ones(len(F), bool)
    for i in range(len(F)):
        dom = np.all(F <= F[i], axis=1) & np.any(F < F[i], axis=1)
        keep[i] = not dom.any()
    return keep


def pareto_front(F):
    F = np.asarray(F, float)
    return F[nondominated(F)] if len(F) else F.reshape(0, 2)


def normalize(F, ideal, nadir):
    """(F - ideal) / (nadir - ideal), coluna a coluna (escala zero vira 1 para não dividir por 0)."""
    span = np.asarray(nadir, float) - np.asarray(ideal, float)
    return (np.asarray(F, float) - np.asarray(ideal, float)) / np.where(span == 0, 1.0, span)


def hypervolume_2d(F, ref):
    """Hipervolume EXATO em 2 objetivos: área dominada por F e limitada por ``ref``."""
    F = np.asarray(F, float)
    ref = np.asarray(ref, float)
    F = F[np.all(F < ref, axis=1)] if len(F) else F.reshape(0, 2)
    if not len(F):
        return 0.0
    F = pareto_front(F)
    F = F[np.argsort(F[:, 0])]
    hv, prev_f2 = 0.0, ref[1]
    for f1, f2 in F:                       # f1 cresce, f2 decresce na fronteira
        hv += (ref[0] - f1) * (prev_f2 - f2)
        prev_f2 = f2
    return float(hv)


def igd(F, ref_front):
    """IGD: média, sobre os pontos da fronteira de referência, da distância ao ponto mais próximo de F."""
    F, R = np.asarray(F, float), np.asarray(ref_front, float)
    if not len(F):
        return float("inf")
    d = np.linalg.norm(R[:, None, :] - F[None, :, :], axis=2)
    return float(d.min(axis=1).mean())


def reference_front(*Fs):
    """Fronteira de referência = não dominados da união das fronteiras de todos os algoritmos/execuções."""
    parts = [np.asarray(F, float).reshape(-1, 2) for F in Fs if len(F)]
    return pareto_front(np.vstack(parts)) if parts else np.zeros((0, 2), dtype=float)


def feasibility_rate(results):
    """Fração de soluções viáveis (CV == 0) entre TODAS as avaliadas (inclui as não simuladas)."""
    return float(np.mean([r.feasible for r in results])) if len(results) else 0.0


def mean_cv(results):
    return float(np.mean([r.cv for r in results])) if len(results) else 0.0


def run_metrics(results, ideal, nadir, ref_front=None, hv_ref=(1.1, 1.1)):
    """Resumo de uma execução a partir de ``EvalResult``.

    HV e IGD usam só soluções VIÁVEIS e MEDIDAS no simulador (``measured``): o Z1 de quem não foi
    simulado é penalidade, e entraria na fronteira como dado falso. ``ref_front`` (já normalizada
    com os mesmos ideal/nadir) é opcional; sem ela o IGD vem como None.
    """
    good = [r for r in results if r.feasible and r.measured]
    Fn = normalize(np.array([r.f for r in good]).reshape(-1, 2), ideal, nadir)
    front = pareto_front(Fn)
    return dict(hv=hypervolume_2d(front, hv_ref), igd=None if ref_front is None else igd(front, ref_front),
                feasibility_rate=feasibility_rate(results), mean_cv=mean_cv(results),
                n_total=len(results), n_feasible=sum(r.feasible for r in results), n_front=len(front))
