"""Protocolo de comparação entre algoritmos (item 5 da auditoria técnica).

Cada função aqui existe para eliminar um viés concreto da comparação NSGA-II x MOEA/D x SG-*:

CONTABILIDADE DE SIMULAÇÕES (``SimLedger``)
    O orçamento era contado em RESULTADOS, que incluem acertos de cache e fenótipos duplicados, e o
    cache em disco é compartilhado: quem roda depois herda simulações de quem rodou antes. Aqui cada
    execução tem o seu livro-caixa LÓGICO: uma simulação é uma chave (fenótipo + semente do MATSim)
    pedida PELA PRIMEIRA VEZ por aquela execução, esteja ela no disco ou não. Assim o orçamento, a
    contagem e o custo (``sim_cost_s``, o tempo ORIGINAL das simulações) não dependem da ordem em que
    algoritmos e sementes foram executados, e o cache continua economizando tempo real.

ORÇAMENTO EXATO (``prefix_at_budget``)
    O pymoo só checa o término ao fim de cada geração, então um algoritmo pode passar do orçamento.
    As métricas são calculadas sobre o prefixo cronológico com ``n_sim <= orçamento``: todos são
    julgados com exatamente o mesmo número de simulações reais.

SEMENTES DO MATSIM (``matsim_seed_for_run``, ``validation_seeds``)
    Antes, uma única semente do MATSim servia a todos os indivíduos e execuções. Agora cada semente
    evolutiva ``s`` define uma semente do MATSim própria (a MESMA para todos os algoritmos na semente
    ``s``: números aleatórios comuns, o que reduz a variância das diferenças entre algoritmos), e as
    sementes de VALIDAÇÃO saem de outro fluxo, nunca vistas pela busca.

REFERÊNCIA FIXA (``ReferenceSpec``)
    ideal/nadir e a fronteira de referência saíam da união das fronteiras do conjunto comparado, então
    HV e IGD mudavam com quem estava na comparação (e o IGD era parcialmente circular). Agora os
    limites são ANALÍTICOS (Z2 exato em n_min/n_max; Z1 a partir da baseline), gravados em
    ``reference.json`` antes da campanha, e a fronteira de referência do IGD é CONGELADA uma vez.

VALIDAÇÃO (``revalidate``)
    Selecionar a fronteira sobre uma única semente faz o resultado final ser otimista (seleção sobre
    ruído). ``revalidate`` reavalia indivíduos com sementes independentes, com a baseline medida nas
    MESMAS sementes e na mesma quantidade.

Nada aqui importa pymoo.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

import numpy as np

from decoder import route_band_count
from evaluator import G_KEYS, MatsimFailed
from metrics import hypervolume_2d, igd, normalize, pareto_front

# fluxos independentes de números aleatórios: nenhuma semente de um fluxo coincide com a de outro
_STREAM_MATSIM = 1
_STREAM_VALIDATION = 2
_STREAM_ANCHOR = 3

STATUS_CLASSES = ("feasible", "sim_infeasible", "unmeasured", "static_infeasible", "failed")


# =====================================================================================
# Sementes
# =====================================================================================
def _derive(stream, *parts):
    """Semente inteira de 31 bits, determinística, a partir de (fluxo, partes)."""
    ss = np.random.SeedSequence([int(stream), *[int(p) for p in parts]])
    return int(ss.generate_state(1, dtype=np.uint32)[0] & 0x7FFFFFFF)


def matsim_seed_for_run(run_seed, mode="run", fixed=4711, avoid=()):
    """Semente do MATSim da execução evolutiva ``run_seed``.

    ``mode="run"``: derivada de ``run_seed`` (igual para todos os algoritmos, diferente entre
    sementes) e distinta de qualquer valor em ``avoid`` (sementes da baseline, por exemplo).
    ``mode="fixed"``: o comportamento antigo, ``fixed`` para todas as execuções.
    """
    if mode == "fixed":
        return int(fixed)
    if mode != "run":
        raise ValueError(f"matsim_seed_mode desconhecido '{mode}': use 'run' ou 'fixed'")
    avoid = {int(a) for a in avoid}
    k = 0
    while True:
        s = _derive(_STREAM_MATSIM, run_seed, k)
        if s not in avoid:
            return s
        k += 1


def validation_seeds(n, avoid=()):
    """``n`` sementes de validação distintas entre si e de ``avoid`` (baseline e sementes da busca).

    Não dependem do algoritmo nem da execução: todas as fronteiras são reavaliadas com o MESMO
    conjunto, o que torna a validação comparável entre algoritmos.
    """
    avoid = {int(a) for a in avoid}
    out, k = [], 0
    while len(out) < int(n):
        s = _derive(_STREAM_VALIDATION, k)
        if s not in avoid and s not in out:
            out.append(s)
        k += 1
    return out


# =====================================================================================
# Contabilidade de simulações reais
# =====================================================================================
def is_real_simulation(result):
    """Só ``static_infeasible`` não chega ao simulador (``failed`` gastou uma tentativa de simulação)."""
    return result.status != "static_infeasible"


class SimLedger:
    """Livro-caixa LÓGICO das simulações reais de UMA execução (ver o docstring do módulo).

    ``register(results)`` recebe resultados na ordem em que foram pedidos e devolve, para cada um, o
    nº acumulado de simulações DEPOIS dele. Uma chave repetida (mesmo fenótipo e semente, pedida de
    novo na mesma execução) não custa nada: um algoritmo que memoriza avaliações também não pagaria.
    """

    def __init__(self):
        self._seen = {}
        self.n_sim = 0
        self.cost_s = 0.0

    def __contains__(self, key):
        return key in self._seen

    def register(self, results):
        cum = []
        for r in results:
            if is_real_simulation(r) and r.key not in self._seen:
                self.n_sim += 1
                self._seen[r.key] = self.n_sim
                self.cost_s += float((r.metrics or {}).get("sim_runtime_s", 0.0) or 0.0)
            cum.append(self.n_sim)
        return cum


def prefix_at_budget(sim_cum, budget):
    """Quantos resultados (em ordem cronológica) cabem em ``budget`` simulações reais.

    ``sim_cum`` é o acumulado devolvido por ``SimLedger.register`` (não decrescente). Resultados sem
    custo (não simulados) logo antes da simulação ``budget + 1`` ficam dentro. ``None`` mantém todos.
    """
    if budget is None:
        return len(sim_cum)
    return int(np.searchsorted(np.asarray(sim_cum, dtype=float), budget, side="right"))


# =====================================================================================
# Status das avaliações (a taxa de viabilidade antiga misturava causas diferentes)
# =====================================================================================
def classify(result):
    """Classe da avaliação: feasible | sim_infeasible | unmeasured | static_infeasible | failed.

    ``unmeasured``: o MATSim rodou mas ninguém embarcou, então o Z1 não foi medido.
    """
    if result.status == "failed":
        return "failed"
    if result.status == "static_infeasible":
        return "static_infeasible"
    if not result.measured:
        return "unmeasured"
    return "feasible" if result.feasible else "sim_infeasible"


def status_counts(results):
    """{classe: contagem} e as taxas correspondentes, sobre as avaliações PEDIDAS (não só as simuladas)."""
    n = len(results)
    counts = {c: 0 for c in STATUS_CLASSES}
    for r in results:
        counts[classify(r)] += 1
    sim = n - counts["static_infeasible"]
    return dict(
        counts=counts,
        rates={c: (counts[c] / n if n else 0.0) for c in STATUS_CLASSES},
        # entre as que foram ao simulador: a taxa que de fato diz algo sobre as restrições simuladas
        feasible_given_simulated=(counts["feasible"] / sim if sim else 0.0),
    )


def eval_log(results, sim_cum):
    """Um registro compacto por avaliação, em ordem cronológica (vai para o ``opt_*.json``)."""
    return [
        dict(i=i, key=r.key, status=r.status, cls=classify(r), n_sim=int(c),
             f=[float(r.f[0]), float(r.f[1])], cv=float(r.cv), feasible=bool(r.feasible),
             measured=bool(r.measured))
        for i, (r, c) in enumerate(zip(results, sim_cum))
    ]


# =====================================================================================
# Fronteira e HV ao longo das simulações (a partir do eval_log)
# =====================================================================================
def _good_points(log, budget=None):
    return [(rec["n_sim"], rec["f"]) for rec in log
            if rec["feasible"] and rec["measured"] and (budget is None or rec["n_sim"] <= budget)]


def front_at_budget(log, budget=None):
    """Fronteira não-dominada (unidades originais) das viáveis e medidas com ``n_sim <= budget``."""
    pts = _good_points(log, budget)
    if not pts:
        return np.zeros((0, 2), dtype=float)
    F = np.asarray([p[1] for p in pts], dtype=float)
    front = pareto_front(F)
    return front[np.argsort(front[:, 0])]


def hv_curve(log, spec, checkpoints):
    """HV (referência FIXA ``spec``) da fronteira acumulada em cada ``checkpoint`` de simulações reais."""
    pts = _good_points(log)
    cps = np.asarray(checkpoints, dtype=float)
    out = np.zeros(len(cps), dtype=float)
    if not pts:
        return out
    n_sim = np.asarray([p[0] for p in pts], dtype=float)
    Fn = spec.normalize(np.asarray([p[1] for p in pts], dtype=float))
    front = np.zeros((0, 2), dtype=float)
    j = 0
    for k, c in enumerate(cps):
        while j < len(pts) and n_sim[j] <= c:
            p = Fn[j]
            if len(front) and (np.all(front <= p, axis=1) & np.any(front < p, axis=1)).any():
                j += 1
                continue
            if len(front):
                front = front[~(np.all(p <= front, axis=1) & np.any(p < front, axis=1))]
            front = np.vstack([front, p])
            j += 1
        out[k] = hypervolume_2d(front, spec.hv_ref)
    return out


# =====================================================================================
# Referência fixa
# =====================================================================================
@dataclass
class ReferenceSpec:
    """Normalização, ponto de referência do HV e (opcional) fronteira de referência CONGELADA.

    ``ideal``/``nadir``/``hv_ref`` definem a caixa de normalização: não dependem de nenhum algoritmo
    nem das execuções comparadas. ``ref_front`` (unidades originais) só existe depois de congelada
    (``freeze_reference_front``); sem ela o IGD fica indefinido (None).
    """
    ideal: tuple
    nadir: tuple
    hv_ref: tuple = (1.1, 1.1)
    ref_front: Optional[list] = None
    ref_front_runs: list = field(default_factory=list)
    source: str = "analytic"
    tag: str = ""
    meta: dict = field(default_factory=dict)

    def normalize(self, F):
        return normalize(np.asarray(F, dtype=float).reshape(-1, 2), self.ideal, self.nadir)

    def hv(self, F):
        F = np.asarray(F, dtype=float).reshape(-1, 2)
        if not len(F):
            return 0.0
        return hypervolume_2d(pareto_front(self.normalize(F)), self.hv_ref)

    def igd(self, F):
        """IGD contra a fronteira congelada, em unidades normalizadas; None se ainda não há fronteira."""
        if not self.ref_front:
            return None
        F = np.asarray(F, dtype=float).reshape(-1, 2)
        Fn = pareto_front(self.normalize(F)) if len(F) else F
        return igd(Fn, self.normalize(np.asarray(self.ref_front, dtype=float)))

    def to_dict(self):
        d = dict(ideal=[float(v) for v in self.ideal], nadir=[float(v) for v in self.nadir],
                 hv_ref=[float(v) for v in self.hv_ref], ref_front=self.ref_front,
                 ref_front_runs=list(self.ref_front_runs), source=self.source, tag=self.tag, meta=self.meta)
        return d

    @classmethod
    def from_dict(cls, d):
        return cls(ideal=tuple(d["ideal"]), nadir=tuple(d["nadir"]), hv_ref=tuple(d.get("hv_ref", (1.1, 1.1))),
                   ref_front=d.get("ref_front"), ref_front_runs=list(d.get("ref_front_runs", [])),
                   source=d.get("source", "analytic"), tag=d.get("tag", ""), meta=d.get("meta", {}))

    def save(self, path):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(p) + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2))
        tmp.replace(p)

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))


def z2_bounds(ev):
    """(Z2 mínimo viável, Z2 máximo) em km, EXATOS (camada estática do avaliador, sem simular).

    Máximo: todas as ``R`` rotas ativas com ``n = n_max`` nas faixas com serviço.
    Mínimo: as ``r_min`` rotas de menor Z2 com ``n = n_min`` (o headway depende apenas de
    ``n[r, h]`` e o Z2 é aditivo por rota, então essa escolha é exata e O(R * H)).
    """
    base = ev.base
    n_hi = np.where(base.mask, np.asarray(base.n_max, dtype=int)[:, None], 0)
    z2_hi = float(ev.static(np.ones(base.R, dtype=int), n_hi)["z2_km"])
    n_lo = np.where(base.mask, np.maximum(np.asarray(ev.n_min, dtype=int), 1), 0)
    per_route = []
    for r in range(base.R):
        n_deps = sum(route_band_count(base, r, h, n_lo[r, h]) for h in range(base.H) if base.mask[r, h])
        per_route.append(n_deps * ev.route_m[r] / 1000.0)
    z2_lo = float(sum(sorted(per_route)[: ev.r_min]))
    return z2_lo, z2_hi


def analytic_reference(ev, z1_bounds=None, measure_z1_ideal=False, hv_ref=(1.1, 1.1), anchor_seed=None):
    """Referência FIXA, calculada só do cenário (``ev`` já calibrado), antes de qualquer campanha.

    Z2: limites exatos (``z2_bounds``). Z1: ``[0, z1_penalty_factor * Z1_baseline]`` por padrão (o mesmo
    fator que o avaliador usa como "pior que qualquer medida"); ``z1_bounds=(lo, hi)`` substitui. Com
    ``measure_z1_ideal`` o limite inferior do Z1 passa a ser o Z1 MEDIDO do serviço máximo (todas as
    rotas, n = n_max): custa 1 simulação, mas dá uma caixa mais justa ao redor da fronteira real.
    """
    if ev.ref is None:
        raise RuntimeError("chame ev.calibrate() antes de analytic_reference()")
    z2_lo, z2_hi = z2_bounds(ev)
    z1_base = float(ev.ref["z1"])
    z1_lo, z1_hi = 0.0, float(ev.cfg.z1_penalty_factor) * z1_base
    meta = dict(z1_base=z1_base, z1_rule="[0, z1_penalty_factor * z1_base]", z2_rule="exato em n_min / n_max")
    if measure_z1_ideal:
        base = ev.base
        n_hi = np.where(base.mask, np.asarray(base.n_max, dtype=int)[:, None], 0)
        seed = _derive(_STREAM_ANCHOR, 0) if anchor_seed is None else int(anchor_seed)
        r = ev.evaluate(np.ones(base.R, dtype=int), n_hi, seed=seed)
        if r.measured:
            z1_lo = float(r.f[0])
            meta.update(z1_rule="[Z1 medido do serviço máximo, z1_penalty_factor * z1_base]", anchor_seed=seed,
                        z1_max_service=z1_lo)
    if z1_bounds is not None:
        z1_lo, z1_hi = float(z1_bounds[0]), float(z1_bounds[1])
        meta.update(z1_rule="definido pelo usuário")
    if not (z1_hi > z1_lo and z2_hi > z2_lo):
        raise ValueError(f"caixa de normalização degenerada: Z1 [{z1_lo}, {z1_hi}], Z2 [{z2_lo}, {z2_hi}]")
    return ReferenceSpec(ideal=(z1_lo, z2_lo), nadir=(z1_hi, z2_hi), hv_ref=tuple(hv_ref), source="analytic",
                         tag=ev.tag, meta=meta)


def load_or_create_reference(ev, path, **kwargs):
    """Carrega ``path`` se existir (e conferir o cenário); senão calcula, grava e devolve.

    Uma vez gravada, a referência NÃO é recalculada: é isso que a mantém fixa entre invocações. Se o
    cenário/configuração mudou (``tag`` diferente), levanta ValueError em vez de misturar escalas.
    """
    p = Path(path)
    if p.exists():
        spec = ReferenceSpec.load(p)
        if spec.tag and spec.tag != ev.tag:
            raise ValueError(
                f"{p} foi criado para outro cenário/configuração (tag {spec.tag} != {ev.tag}). "
                "Apague-o para recriar, sabendo que HV/IGD de campanhas anteriores deixam de ser comparáveis.")
        return spec
    spec = analytic_reference(ev, **kwargs)
    spec.save(p)
    return spec


def freeze_reference_front(spec, fronts_by_run):
    """Congela a fronteira de referência do IGD: não-dominados da união de ``{rótulo: front_f}``.

    Chame UMA vez, com as execuções de TODOS os algoritmos da campanha (e, se houver, execuções longas
    de referência); depois, só reutilize. Devolve uma nova ``ReferenceSpec``.
    """
    arrs = [np.asarray(F, dtype=float).reshape(-1, 2) for F in fronts_by_run.values() if len(F)]
    if not arrs:
        raise ValueError("nenhuma fronteira para congelar")
    front = pareto_front(np.vstack(arrs))
    front = front[np.argsort(front[:, 0])]
    return replace(spec, ref_front=front.tolist(), ref_front_runs=sorted(fronts_by_run))


# =====================================================================================
# Validação com sementes independentes
# =====================================================================================
def revalidate(ev, individuals, seeds, ref, workers=1):
    """Reavalia cada indivíduo em TODAS as ``seeds`` e agrega (média), contra a baseline ``ref``.

    ``ref`` deve vir de ``ev.measure_reference(seeds)``: a baseline medida com as mesmas sementes e a
    mesma quantidade. Z2 e as restrições estáticas são exatos. ``workers > 1`` paraleliza as simulações
    ``(indivíduo, semente)`` via ``ThreadPoolExecutor``. Devolve um dict por indivíduo com
    ``f`` (Z1 médio, Z2), ``z1_per_seed``, ``g``, ``cv``, ``feasible`` e ``measured``.
    """
    seeds = list(seeds)
    # Pré-executa simulações em paralelo quando workers > 1 (cache interno por chave evita duplicatas)
    sim_cache = {}
    if workers > 1 and individuals and seeds:
        jobs = {}
        for i, ind in enumerate(individuals):
            for s in seeds:
                k = ev.key(ind.y, ind.n, s)
                jobs.setdefault(k, (ind.y, ind.n, s))
        with ThreadPoolExecutor(workers) as ex:
            futs = {k: ex.submit(ev.simulate, y, n, s) for k, (y, n, s) in jobs.items()}
            for k, fut in futs.items():
                try:
                    sim_cache[k] = (fut.result()[0], None)
                except MatsimFailed as e:
                    sim_cache[k] = (None, str(e))

    out = []
    for ind in individuals:
        st = ev.static(ind.y, ind.n)
        g = ev.static_constraints(st)
        sims, err = [], None
        for s in seeds:
            k = ev.key(ind.y, ind.n, s)
            if k in sim_cache:
                sim, e = sim_cache[k]
                if e is not None:
                    err = e
                    break
                sims.append(sim)
            else:
                try:
                    sims.append(ev.simulate(ind.y, ind.n, s)[0])
                except MatsimFailed as e:
                    err = str(e)
                    break
        if err is not None:
            out.append(dict(f=[float("nan"), float(st["z2_km"])], z1_per_seed=[], g=g, cv=float("inf"),
                            feasible=False, measured=False, error=err))
            continue
        agg = dict(avg_wait=float(np.mean([s["avg_wait"] for s in sims])),
                   avg_score=float(np.mean([s["avg_score"] for s in sims])),
                   pt_users=float(np.mean([s["pt_users"] for s in sims])),
                   max_load_ratio=float(np.max([s.get("max_load_ratio", 0.0) for s in sims])))
        measured = all(s["n_boardings"] > 0 for s in sims)
        g.update(ev.sim_constraints(agg, ref=ref))
        full = {k: float(g.get(k, 0.0)) for k in G_KEYS}
        cv = sum(max(0.0, v) for v in full.values())
        out.append(dict(f=[agg["avg_wait"], float(st["z2_km"])], z1_per_seed=[float(s["avg_wait"]) for s in sims],
                        g=full, cv=cv, feasible=cv <= 1e-9, measured=measured))
    return out
