"""Análises da P1 (validar o cenário e medir o ruído). Sem I/O de orquestração: só funções puras
e leitores de saída do MATSim, para poderem ser testados sem o simulador.

O QUE CADA FUNÇÃO RESPONDE (item do guia, risco, portão)
---------------------------------------------------------
* ``analyze_events`` / ``per_iteration_metrics``  Z1, usuários, embarques por faixa e por linha,
      espera de cada embarque (-> CVw) e impressão digital dos eventos (-> determinismo, R20).
* ``plans_summary`` / ``config_checks``           validação estática do cenário (R01, R02).
* ``analyze_noise``                               desvio por métrica, razão ruído/tolerância,
      R, δ e κ necessários, taxa de falsa rejeição da baseline, CRN, resolução de Z1 (G1; R02, R03).
* ``required_n`` / ``achieved_eps``               população-alvo N ≥ (z·CVw/ε)² (R02).
* ``convergence_analysis``                        ruído de replanejamento e iteração de
      estabilização, com e sem desligar a inovação (R04).
* ``timing_stats`` / ``project_hours``            tempo por simulação e custo dos planos (G3, R12).
* ``compare_runs``                                determinismo: mesmo indivíduo, mesma semente (R20).

CONVENÇÕES
----------
Z1 em minutos, tempos de evento em segundos. "Viável com margem": z·EP <= margem, em que EP é o
erro-padrão da diferença entre o teste (média de R sementes) e a referência (média de k sementes):
EP² = σ_s²/R + σ_0²/k. Todos os desvios usam ddof=1 (sementes são amostra).
"""
import collections
import hashlib
import math
from pathlib import Path

import numpy as np
from lxml import etree
from scipy import stats as sps

from evaluator import _free, _open, find_events          # noqa: F401  (find_events reexportada)

_MASK128 = (1 << 128) - 1
EVENT_ENTERS = ("PersonEntersVehicle", "PersonEntersPtVehicle")


# =====================================================================================
# Estatística básica
# =====================================================================================
def ms(x):
    """{n, mean, sd, cv, min, max} de uma amostra (sd com ddof=1; None quando n < 2)."""
    a = np.asarray([v for v in x if v is not None], float)
    n = int(a.size)
    if n == 0:
        return dict(n=0, mean=None, sd=None, cv=None, min=None, max=None)
    mean = float(a.mean())
    sd = float(a.std(ddof=1)) if n > 1 else None
    cv = (sd / abs(mean)) if (sd is not None and mean != 0) else None
    return dict(n=n, mean=mean, sd=sd, cv=cv, min=float(a.min()), max=float(a.max()))


def zq(conf=0.95, two_sided=False):
    """Quantil normal: ``two_sided`` -> z de 1-(1-conf)/2 (1,96 para 95%); senão z de conf (1,645)."""
    return float(sps.norm.ppf(1 - (1 - conf) / 2 if two_sided else conf))


def tq(conf=0.95, df=None, two_sided=False):
    """Quantil t de Student com ``df`` graus de liberdade (cai para normal ``zq`` se ``df`` for None)."""
    if df is None:
        return zq(conf, two_sided)
    q = 1 - (1 - conf) / 2 if two_sided else conf
    return float(sps.t.ppf(q, df=max(1, int(df))))


def required_n(cv, eps=0.05, conf=0.95):
    """Menor N (limite inferior sob independência) com erro relativo da média <= eps: N >= (z·CVw/eps)^2."""
    if cv is None or eps <= 0:
        return None
    return int(math.ceil((zq(conf, True) * cv / eps) ** 2))


def achieved_eps(n, cv, conf=0.95):
    """Erro relativo da média de Z1 com n observações: z·CVw/√n."""
    if cv is None or n <= 0:
        return None
    return zq(conf, True) * cv / math.sqrt(n)


def _sd0(x):
    return 0.0 if x is None else float(x)


# =====================================================================================
# Eventos do MATSim
# =====================================================================================
def analyze_events(path, band_of, n_bands, fingerprint=True):
    """Lê UM arquivo de eventos (xml / .gz / .zst) em streaming e devolve tudo o que a P1 usa.

    Espera de um embarque = ``PersonEntersVehicle`` - ``waitingForPt`` da mesma pessoa (mesma
    definição do ``evaluator.events_metrics``, que é o Z1 do projeto). A linha do embarque vem do
    último ``TransitDriverStarts`` do veículo. ``unserved`` = pessoas que esperaram e nunca embarcaram
    depois disso (viés de sobrevivência do Z1, R05). A faixa é a do instante do embarque.

    ``fingerprint``: ``fp_set`` (hash que ignora a ORDEM dos eventos) e ``fp_seq`` (sensível à ordem),
    para provar determinismo (R20).
    """
    waiting, veh_line, veh_route, waits = {}, {}, {}, []
    n_events, fp_set, fp_seq = 0, 0, hashlib.md5()
    with _open(path) as f:
        for _, el in etree.iterparse(f, events=("end",), tag="event", load_dtd=False,
                                     no_network=True, huge_tree=True):
            n_events += 1
            kind = el.get("type")
            if fingerprint:
                line = kind + "|" + "|".join(f"{k}={v}" for k, v in sorted(el.attrib.items()))
                h = hashlib.md5(line.encode()).digest()
                fp_seq.update(h)
                fp_set = (fp_set + int.from_bytes(h, "big")) & _MASK128
            if kind == "TransitDriverStarts":
                vid = el.get("vehicleId")
                veh_line[vid] = el.get("transitLineId")
                veh_route[vid] = el.get("transitRouteId")
            elif kind == "waitingForPt":
                waiting[el.get("agent") or el.get("person")] = float(el.get("time"))
            elif kind in EVENT_ENTERS:
                who = el.get("person")
                t0 = waiting.pop(who, None)
                if t0 is not None:
                    t = float(el.get("time"))
                    vid = el.get("vehicle")
                    waits.append((t, t - t0, veh_line.get(vid, "?"), veh_route.get(vid, "?"), who))
            _free(el)
    if n_events == 0:
        raise ValueError(f"{path} não tem <event>")
    w = np.array([x[1] for x in waits], float)
    by_band = [dict(band=h, boardings=0, wait_mean_min=None) for h in range(n_bands)]
    by_line = {}
    by_route = {}
    for h in range(n_bands):
        sel = [x[1] for x in waits if band_of(x[0]) == h]
        by_band[h].update(boardings=len(sel), wait_mean_min=(float(np.mean(sel)) / 60 if sel else None))
    for ln in sorted({x[2] for x in waits}):
        rows = [x for x in waits if x[2] == ln]
        by_line[ln] = dict(boardings=len(rows), wait_mean_min=float(np.mean([x[1] for x in rows])) / 60,
                           by_band=[sum(1 for x in rows if band_of(x[0]) == h) for h in range(n_bands)])
    for rt in sorted({x[3] for x in waits}):
        rows = [x for x in waits if x[3] == rt]
        by_route[rt] = dict(boardings=len(rows), wait_mean_min=float(np.mean([x[1] for x in rows])) / 60,
                            by_band=[sum(1 for x in rows if band_of(x[0]) == h) for h in range(n_bands)])
    mean_s = float(w.mean()) if w.size else None
    sd_s = float(w.std(ddof=1)) if w.size > 1 else None
    out = dict(file=Path(path).name, n_events=n_events, n_boardings=int(w.size),
               pt_users=len({x[4] for x in waits}), unserved=len(waiting),
               wait_mean_min=(mean_s / 60 if mean_s is not None else None),
               wait_sd_min=(sd_s / 60 if sd_s is not None else None),
               cv_w=(sd_s / mean_s if (sd_s is not None and mean_s) else None),
               by_band=by_band, by_line=by_line, by_route=by_route, waits_s=[round(float(v), 1) for v in w])
    if fingerprint:
        out.update(fp_set=format(fp_set, "032x"), fp_seq=fp_seq.hexdigest())
    return out


def read_score_series(out_dir):
    """{iteração: avg_executed} lido de ``scorestats.csv`` (separador e coluna pelo cabeçalho)."""
    p = Path(out_dir) / "scorestats.csv"
    if not p.exists():
        return {}
    lines = [ln for ln in p.read_text(errors="replace").splitlines() if ln.strip()]
    if len(lines) < 2:
        return {}
    delim = max(";\t,", key=lines[0].count)
    cols = [c.strip().lower().replace(".", "").replace(" ", "_") for c in lines[0].split(delim)]
    ie = next((i for i, c in enumerate(cols) if "executed" in c), 1)
    ii = next((i for i, c in enumerate(cols) if c.startswith("iter")), 0)
    out = {}
    for ln in lines[1:]:
        parts = ln.split(delim)
        try:
            fix = (lambda s: float(s.strip() if delim == "," else s.strip().replace(",", ".")))  # noqa: E731
            out[int(fix(parts[ii]))] = fix(parts[ie])
        except (IndexError, ValueError):
            continue
    return out


def iteration_event_files(out_dir):
    """{iteração: arquivo} de ``ITERS/it.K/K.events.xml*`` (existem para cada K se writeEventsInterval=1)."""
    res = {}
    for p in (Path(out_dir) / "ITERS").glob("it.*/*.events.xml*"):
        try:
            res[int(p.parent.name.split(".")[1])] = p
        except (IndexError, ValueError):
            continue
    return dict(sorted(res.items()))


def per_iteration_metrics(out_dir, band_of, n_bands):
    """Série por iteração: Z1, usuários, embarques, sem atendimento e score (para a convergência, R04)."""
    score = read_score_series(out_dir)
    series = []
    for k, path in iteration_event_files(out_dir).items():
        a = analyze_events(path, band_of, n_bands, fingerprint=False)
        series.append(dict(it=k, z1=a["wait_mean_min"], users=a["pt_users"], boardings=a["n_boardings"],
                           unserved=a["unserved"], score=score.get(k)))
    return series


def read_effective_param(out_dir, name):
    """Valor de um parâmetro no ``output_config.xml`` (o config que o MATSim REALMENTE usou) ou None.
    Serve para provar que um parâmetro ``extra`` (ex.: fractionOfIterationsToDisableInnovation) pegou."""
    p = Path(out_dir) / "output_config.xml"
    if not p.exists():
        return None
    try:
        tree = etree.parse(str(p), etree.XMLParser(load_dtd=False, no_network=True, huge_tree=True))
    except etree.XMLSyntaxError:
        return None
    vals = tree.xpath(f"//param[@name='{name}']/@value")
    return vals[0] if vals else None


# =====================================================================================
# Validação estática do cenário
# =====================================================================================
def _hms_to_s(v):
    if v is None:
        return None
    v = v.strip()
    if ":" in v:
        h, m, *s = v.split(":")
        return int(h) * 3600 + int(m) * 60 + (float(s[0]) if s else 0.0)
    return float(v)


def plans_summary(plans_path, band_of, n_bands):
    """Resumo do arquivo de plans: nº de agentes, subpopulações, janela de saída, histograma de saídas
    por faixa, concentração de destinos e tipos de atividade. Não precisa do MATSim (R01, R02)."""
    n, subs, deps, dests, origins, acts, modes = 0, collections.Counter(), [], collections.Counter(), [], \
        collections.Counter(), collections.Counter()
    with _open(plans_path) as f:
        for _, el in etree.iterparse(f, events=("end",), tag="person", load_dtd=False, no_network=True,
                                     huge_tree=True):
            n += 1
            subs[(el.xpath("attributes/attribute[@name='subpopulation']/text()") or ["(sem)"])[0]] += 1
            plan = (el.xpath("plan[@selected='yes']") or el.xpath("plan") or [None])[0]
            if plan is not None:
                a = plan.findall("activity")
                if a:
                    t = _hms_to_s(a[0].get("end_time"))
                    if t is not None:
                        deps.append(t)
                    origins.append(a[0].get("link"))
                    dests[a[-1].get("link")] += 1
                    for x in a:
                        acts[x.get("type")] += 1
                for lg in plan.findall("leg"):
                    modes[lg.get("mode")] += 1
            _free(el)
    by_band = [sum(1 for t in deps if band_of(t) == h) for h in range(n_bands)]
    top = dests.most_common(1)
    return dict(n_agents=n, subpopulations=dict(subs), activity_types=sorted(acts), modes=dict(modes),
                departure_min_h=(min(deps) / 3600 if deps else None),
                departure_max_h=(max(deps) / 3600 if deps else None),
                departures_by_band=by_band,
                top_destination=(top[0][0] if top else None),
                top_destination_share=(top[0][1] / n if (top and n) else None),
                n_destinations=len(dests),
                link_ids=sorted({*origins, *dests}))


def config_checks(config_path):
    """Subpopulações com estratégia e atividades com parâmetros de score no config do template."""
    tree = etree.parse(str(config_path), etree.XMLParser(load_dtd=False, no_network=True, huge_tree=True))
    subs = set(tree.xpath("//parameterset[@type='strategysettings']/param[@name='subpopulation']/@value"))
    acts = set(tree.xpath("//parameterset[@type='activityParams']/param[@name='activityType']/@value"))
    return dict(strategy_subpopulations=sorted(subs), scored_activities=sorted(acts))


# =====================================================================================
# Ruído entre sementes (G1; R02, R03)
# =====================================================================================
def _eff(sd_s, r, sd_0, k):
    return math.sqrt(_sd0(sd_s) ** 2 / r + _sd0(sd_0) ** 2 / k)


def _r_needed(z, sd_s, sd_0, k, margin):
    """Menor R tal que z·EP <= margem. None quando só a referência (k sementes) já estoura a margem."""
    if margin <= 0:
        return None
    if _sd0(sd_s) == 0:
        return 1 if z * _sd0(sd_0) / math.sqrt(k) <= margin else None
    room = margin ** 2 - z ** 2 * _sd0(sd_0) ** 2 / k
    return None if room <= 0 else max(1, int(math.ceil(z ** 2 * _sd0(sd_s) ** 2 / room)))


def baseline_false_reject(score, users, *, delta, kappa, r, k_ref, n_draws=20000, seed=0):
    """Taxa EMPÍRICA com que a baseline seria rejeitada só por ruído: referência = média de k_ref
    sementes, teste = média de r OUTRAS sementes (sorteios sem reposição entre as sementes medidas).
    None se r + k_ref excede o nº de sementes."""
    s = len(score)
    if r + k_ref > s:
        return None
    rng = np.random.default_rng(seed)
    idx = np.argsort(rng.random((n_draws, s)), axis=1)
    sc, us = np.asarray(score, float)[idx], np.asarray(users, float)[idx]
    ref_s, ref_u = sc[:, :k_ref].mean(1), us[:, :k_ref].mean(1)
    te_s, te_u = sc[:, k_ref:k_ref + r].mean(1), us[:, k_ref:k_ref + r].mean(1)
    v_s = te_s < ref_s - delta * np.abs(ref_s) - 1e-12
    v_c = np.where(ref_u > 0, te_u / np.where(ref_u > 0, ref_u, 1.0), 1.0) < kappa - 1e-12
    return dict(score=float(v_s.mean()), coverage=float(v_c.mean()), any=float((v_s | v_c).mean()))


def crn_analysis(rows):
    """Números aleatórios comuns: a semente move soluções diferentes no MESMO sentido?
    Só usa sementes presentes em todas as soluções. ``var_ratio`` = Var(a-b)/(Var(a)+Var(b)); < 1 e
    correlação alta => comparar soluções na MESMA semente reduz o ruído da comparação."""
    sols = sorted({r["sol"] for r in rows})
    common = set.intersection(*[{r["seed"] for r in rows if r["sol"] == s} for s in sols]) if sols else set()
    seeds = sorted(common)
    out = {"seeds": seeds}
    if len(sols) < 2 or len(seeds) < 3:
        return out
    for key in ("avg_wait", "avg_score", "pt_users"):
        mat = np.array([[next(r[key] for r in rows if r["sol"] == s and r["seed"] == sd) for sd in seeds]
                        for s in sols], float)
        cors, vrs = [], []
        for i in range(len(sols)):
            for j in range(i + 1, len(sols)):
                a, b = mat[i], mat[j]
                if a.std() > 0 and b.std() > 0:
                    cors.append(float(np.corrcoef(a, b)[0, 1]))
                    vrs.append(float(np.var(a - b, ddof=1) / (np.var(a, ddof=1) + np.var(b, ddof=1))))
        out[key] = dict(mean_corr=(float(np.mean(cors)) if cors else None),
                        mean_var_ratio=(float(np.mean(vrs)) if vrs else None), n_pairs=len(cors))
    return out


def z1_mde(sd, r, conf=0.95, power=0.8, df=None):
    """Menor diferença de Z1 (min) detectável entre duas soluções com r sementes cada (teste bilateral).

    Quando ``df`` é informado (graus de liberdade do desvio agrupado), usa quantis t de Student em vez
    da aproximação normal (evitando subestimar o MDE com amostras pequenas de sementes).
    """
    return None if sd is None else (tq(conf, df=df, two_sided=True) + tq(power, df=df)) * sd * math.sqrt(2.0 / r)


def analyze_noise(rows, *, delta=0.05, kappa=0.95, r=1, k_ref=3, conf=0.95, ref="baseline",
                  n_draws=20000, seed=0):
    """Ruído entre sementes por solução e comparação com as tolerâncias das restrições.

    ``rows``: dicts com sol, seed, avg_wait (Z1), avg_score, pt_users (+ n_agents, n_boardings, unserved).
    ``r``: sementes por candidato na busca (padrão 1); ``k_ref``: sementes que definem a referência da baseline.

    Razão ruído/tolerância (por solução s, restrição de score; a de cobertura é análoga em nº de usuários):
        margem   = δ·|score_ref|                      (cobertura: (1-κ)·usuários_ref)
        razão    = z·√(σ_s²/r + σ_0²/k) / margem      (z unilateral de ``conf``)
    razão < 1: a baseline não é rejeitada por ruído com confiança ``conf``. Pela regra do projeto,
    < 0,6 = ok, 0,6–1 = limítrofe (σ medido com ~10 sementes tem ±25% de incerteza), >= 1 = falha.
    """
    sols = sorted({x["sol"] for x in rows})
    if ref not in sols:
        return dict(error=f"solução de referência '{ref}' sem sementes simuladas")
    tab = {}
    for s in sols:
        rs = [x for x in rows if x["sol"] == s]
        tab[s] = dict(n=len(rs), seeds=sorted(x["seed"] for x in rs), z1=ms([x["avg_wait"] for x in rs]),
                      score=ms([x["avg_score"] for x in rs]), users=ms([x["pt_users"] for x in rs]),
                      boardings=ms([x["n_boardings"] for x in rs]),
                      unserved=ms([x.get("unserved") for x in rs]))
    b = tab[ref]
    if b["n"] < 2:
        return dict(error="a baseline tem menos de 2 sementes: não há como medir ruído", table=tab)
    df_ref = max(1, b["n"] - 1)
    z = tq(conf, df=df_ref)
    ref_score, ref_users = b["score"]["mean"], b["users"]["mean"]
    m_score = delta * abs(ref_score)
    m_users = (1 - kappa) * ref_users
    per = {}
    for s in sols:
        t = tab[s]
        if t["n"] < 2:
            continue
        sd_sc, sd_us = t["score"]["sd"], t["users"]["sd"]
        e_sc, e_us = _eff(sd_sc, r, b["score"]["sd"], k_ref), _eff(sd_us, r, b["users"]["sd"], k_ref)
        per[s] = dict(
            score_ratio=(z * e_sc / m_score if m_score > 0 else None),
            coverage_ratio=(z * e_us / m_users if m_users > 0 else None),
            r_needed_score=_r_needed(z, sd_sc, b["score"]["sd"], k_ref, m_score),
            r_needed_coverage=_r_needed(z, sd_us, b["users"]["sd"], k_ref, m_users),
            delta_min=(z * e_sc / abs(ref_score) if ref_score else None),
            kappa_max=(1 - z * e_us / ref_users if ref_users else None),
            score_slack=t["score"]["mean"] - (ref_score - m_score),          # >= 0: cumpre em média
            coverage_mean=t["users"]["mean"] / ref_users if ref_users else None)
        per[s]["ratio"] = max([v for v in (per[s]["score_ratio"], per[s]["coverage_ratio"]) if v is not None], default=0.0)
    worst = max(per.values(), key=lambda v: v["ratio"]) if per else None
    ratio = worst["ratio"] if worst else None
    status = None if ratio is None else ("ok" if ratio < 0.6 else "limitrofe" if ratio < 1 else "falha")

    grid = {}
    for rr in (1, 3, 5):
        grid[str(rr)] = dict(
            delta_min=max(z * _eff(tab[s]["score"]["sd"], rr, b["score"]["sd"], k_ref) / abs(ref_score)
                          for s in per) if ref_score else None,
            kappa_max=min(1 - z * _eff(tab[s]["users"]["sd"], rr, b["users"]["sd"], k_ref) / ref_users
                          for s in per) if ref_users else None)
    r_need = [per[s][k] for s in per for k in ("r_needed_score", "r_needed_coverage")]
    r_recommended = None if any(v is None for v in r_need) else max(r_need)
    base_rows = sorted((x for x in rows if x["sol"] == ref), key=lambda x: x["seed"])
    fr = {str(rr): baseline_false_reject([x["avg_score"] for x in base_rows], [x["pt_users"] for x in base_rows],
                                         delta=delta, kappa=kappa, r=rr, k_ref=k_ref, n_draws=n_draws, seed=seed)
          for rr in (1, 3, 5)}
    sd_pool = math.sqrt(np.mean([tab[s]["z1"]["sd"] ** 2 for s in tab if tab[s]["z1"]["sd"] is not None])) \
        if any(tab[s]["z1"]["sd"] is not None for s in tab) else None
    df_pool = sum(tab[s]["n"] - 1 for s in tab if tab[s]["z1"]["sd"] is not None) or None
    welch = {}
    a = [x["avg_wait"] for x in base_rows]
    for s in sols:
        if s == ref or tab[s]["n"] < 2:
            continue
        c = [x["avg_wait"] for x in rows if x["sol"] == s]
        if np.std(a) <= 1e-9 and np.std(c) <= 1e-9:        # valores idênticos (a std em ponto flutuante não dá 0 exato)
            continue
        welch[s] = dict(diff_min=float(np.mean(c) - np.mean(a)),
                        p=float(sps.ttest_ind(c, a, equal_var=False).pvalue))
    multi = [t for t in tab.values() if t["n"] >= 2]
    seed_invariant = bool(multi) and all(
        (t[m]["sd"] or 0.0) <= 1e-9 for t in multi for m in ("z1", "score", "users"))
    return dict(
        seed_invariant=seed_invariant,
        params=dict(delta=delta, kappa=kappa, r=r, k_ref=k_ref, conf=conf, z=z), ref=ref, table=tab,
        per_solution=per, worst_ratio=ratio, status=status,
        worst_solution=(next(s for s in per if per[s] is worst) if worst else None),
        margins=dict(score=m_score, users=m_users, ref_score=ref_score, ref_users=ref_users,
                     coverage_resolution_pp=(100.0 / ref_users if ref_users else None),
                     tolerated_user_losses=(int(math.floor(m_users + 1e-9)) if ref_users else None)),
        grid=grid, r_recommended=r_recommended, baseline_false_reject=fr, crn=crn_analysis(rows),
        z1_mde={str(rr): z1_mde(sd_pool, rr, df=df_pool) for rr in (1, 3, 5)}, z1_sd_pooled=sd_pool, z1_vs_baseline=welch)


# =====================================================================================
# Convergência do replanejamento (R04)
# =====================================================================================
def stabilization_iteration(values, its, *, w=3, tol_rel=0.05, tail=5):
    """Primeira iteração a partir da qual a média móvel (janela w) fica a ±tol_rel da média das
    últimas ``tail`` iterações até o fim. None se nunca estabiliza."""
    v = np.asarray(values, float)
    if len(v) < max(w, tail) + 1 or np.isnan(v).any():
        return None
    final = v[-tail:].mean()
    tol = tol_rel * max(abs(final), 1e-9)
    roll = np.convolve(v, np.ones(w) / w, mode="valid")
    bad = np.where(np.abs(roll - final) > tol)[0]
    j0 = 0 if bad.size == 0 else int(bad[-1]) + 1
    return None if j0 >= len(roll) else int(its[j0 + w - 1])


def convergence_analysis(runs, *, windows=(1, 3, 5), tail=5, tol_rel=0.05):
    """``runs``: [{variant, seed, series:[{it, z1, score, users, ...}]}] -> por variante e métrica:
    sd entre sementes do valor da última iteração e da média das últimas w (quanto averiguar ajuda),
    sd DENTRO da execução nas últimas ``tail`` iterações (ruído de replanejamento), a razão ρ entre os
    dois e a iteração de estabilização (mediana entre sementes)."""
    out = {}
    for var in sorted({r["variant"] for r in runs}):
        rs = [r for r in runs if r["variant"] == var and r["series"]]
        if not rs:
            continue
        common = sorted(set.intersection(*[{p["it"] for p in r["series"]} for r in rs]))
        res = dict(seeds=[r["seed"] for r in rs], n_iterations=len(common), metrics={})
        if len(common) < tail + 1:
            res["error"] = f"só {len(common)} iterações comuns; precisa de pelo menos {tail + 1}"
            out[var] = res
            continue
        for key in ("z1", "score", "users"):
            mat = np.array([[next(p[key] for p in r["series"] if p["it"] == k) for k in common] for r in rs], float)
            if np.isnan(mat).any():
                continue
            by_w = {}
            for w in windows:
                if w <= len(common):
                    m = mat[:, -w:].mean(1)
                    by_w[str(w)] = dict(mean=float(m.mean()), between_sd=(float(m.std(ddof=1)) if len(m) > 1 else None))
            within = float(np.mean(mat[:, -tail:].std(axis=1, ddof=1)))
            b1 = by_w["1"]["between_sd"] if "1" in by_w else None
            stab = [stabilization_iteration(mat[i], common, tol_rel=tol_rel, tail=tail) for i in range(len(rs))]
            ok = [x for x in stab if x is not None]
            res["metrics"][key] = dict(
                by_window=by_w, within_sd_tail=within, rho=(within / b1 if b1 else None),
                stabilization_it=(float(np.median(ok)) if ok else None), n_not_stable=len(stab) - len(ok),
                first_it_mean=float(mat[:, 0].mean()), last_it_mean=float(mat[:, -1].mean()))
        out[var] = res
    return out


def recommend_convergence(conv, template_last_iteration, *, ratio_gain=0.8):
    """Regra explícita para o relatório: (1) iteração de estabilização = max entre Z1 e score da melhor
    variante; (2) corte de inovação recomendado se reduz o sd entre sementes (Z1 e score) a <= ``ratio_gain``
    do original; (3) média das últimas 5 iterações se ρ >= 0,5 na variante escolhida; (4) ``note`` quando a
    estabilização fica nos últimos 20% do estudo ou alguma semente não estabiliza (o estudo foi curto)."""
    conv = {k: v for k, v in (conv or {}).items() if v.get("metrics")}
    if not conv:
        return None

    def between1(var, key):
        m = conv.get(var, {}).get("metrics", {}).get(key)
        return None if not m else m["by_window"].get("1", {}).get("between_sd")

    chosen = next(iter(conv))
    cut = next((v for v in conv if v != "as_is"), None)
    basis = "sd entre sementes"

    def ratios(kind):
        """cut/as_is do ruído (entre sementes ou dentro da execução) só nas métricas em que o ruído do as_is
        passa de 1% da média: métrica já estável nas duas variantes não deve bloquear a escolha."""
        out = []
        for k in ("z1", "score"):
            ma, mc = conv["as_is"]["metrics"].get(k), conv[cut]["metrics"].get(k)
            if not ma or not mc:
                continue
            if kind == "between":
                sa, sc = ma["by_window"].get("1", {}).get("between_sd"), mc["by_window"].get("1", {}).get("between_sd")
            else:
                sa, sc = ma["within_sd_tail"], mc["within_sd_tail"]
            if sa is not None and sc is not None and sa > 0.01 * max(abs(ma["last_it_mean"]), 1e-9):
                out.append(sc / sa)
        return out

    if "as_is" in conv and cut is not None:
        r = ratios("between")
        if not r:                   # 1 semente ou resultado idêntico entre sementes: compara o sd DENTRO da execução
            basis = "sd dentro da execução (não há variação entre sementes)"
            r = ratios("within")
        chosen = cut if (r and max(r) <= ratio_gain) else "as_is"
    elif "as_is" in conv:
        chosen = "as_is"
    mets = conv[chosen]["metrics"]
    n_it = conv[chosen]["n_iterations"]
    keys = [k for k in ("z1", "score") if k in mets]
    stabs = [mets[k]["stabilization_it"] for k in keys if mets[k]["stabilization_it"] is not None]
    rho = max([mets[k]["rho"] for k in keys if mets[k]["rho"] is not None] or [0.0])
    if basis != "sd entre sementes":        # sem ρ: média das últimas 5 só se a série ainda oscila (> 1% da média)
        osc = any(mets[k]["within_sd_tail"] > 0.01 * abs(mets[k]["last_it_mean"]) for k in keys)
        rho = 0.5 if osc else 0.0
    stab = max(stabs) if stabs else None
    unstable = sum(mets[k]["n_not_stable"] for k in keys)
    note = None
    if stab is None or unstable or stab > 0.8 * n_it:
        note = (f"a série não estabiliza com folga dentro das {n_it} iterações estudadas: "
                "aumente --conv-iterations antes de fixar lastIteration")
    return dict(variant=chosen, stabilization_it=stab, last_iteration=(int(math.ceil(stab * 1.2)) if stab is not None else None),
                average_last=(5 if rho >= 0.5 else 1), rho=rho, basis=basis, studied_iterations=n_it,
                template_last_iteration=template_last_iteration, note=note)


# =====================================================================================
# Tempo e custo (G3, R12)
# =====================================================================================
def timing_stats(xs):
    a = np.asarray([x for x in xs if x is not None], float)
    if a.size == 0:
        return None
    return dict(n=int(a.size), median_s=float(np.median(a)), p90_s=float(np.percentile(a, 90)),
                mean_s=float(a.mean()), max_s=float(a.max()))


def effective_seconds(batches, workers=None):
    """Segundos de relógio por simulação NOVA (já inclui o paralelismo): soma(wall)/soma(n novas)."""
    bs = [b for b in batches if b.get("n_fresh", 0) > 0 and (workers is None or b.get("workers") == workers)]
    n = sum(b["n_fresh"] for b in bs)
    return (sum(b["wall_s"] for b in bs) / n) if n else None


PLANS = {"completo (3 alg × 30 exec × 1000 sim)": 3 * 30 * 1000,
         "realista (3 alg × 10 exec × 400 sim)": 3 * 10 * 400}


def project_hours(eff_s, plans=None):
    """Horas de relógio de cada plano de experimentos dado o custo efetivo por simulação."""
    return {k: (v * eff_s / 3600.0 if eff_s is not None else None) for k, v in (plans or PLANS).items()}


# =====================================================================================
# Determinismo (R20)
# =====================================================================================
def compare_runs(a, b, tol=1e-9):
    """Compara duas execuções do MESMO indivíduo com a MESMA semente: ``{"sim": {...}, "detail": {...}}``."""
    keys = ("avg_wait", "avg_score", "pt_users", "n_boardings")
    diffs = {k: abs(float(a["sim"][k]) - float(b["sim"][k])) for k in keys}
    da, db = a.get("detail") or {}, b.get("detail") or {}
    fp = lambda d, k: d.get(k)                                                      # noqa: E731
    same_set = fp(da, "fp_set") is not None and fp(da, "fp_set") == fp(db, "fp_set")
    same_seq = fp(da, "fp_seq") is not None and fp(da, "fp_seq") == fp(db, "fp_seq")
    return dict(max_abs_diff=diffs, identical_metrics=all(d <= tol for d in diffs.values()),
                identical_event_set=bool(same_set), identical_event_order=bool(same_seq),
                events_compared=bool(da.get("fp_set") and db.get("fp_set")))


# =====================================================================================
# R01: genes sem efeito
# =====================================================================================
def inert_genes(mask, boardings_by_line_band, lines, min_boardings=1.0):
    """Genes (l, h) com serviço na baseline (mask) e média de embarques < ``min_boardings`` por execução.

    ``boardings_by_line_band``: {id_da_linha: [embarques médios por faixa]}. Esses genes só mexem em
    Z2 (e em nada de Z1, score ou usuários) enquanto o roteamento não os usar: a fronteira fica
    artificial (R01). Devolve (lista de (l, h), nº de genes com serviço)."""
    out, total = [], 0
    for l, ln in enumerate(lines):
        for h in range(mask.shape[1]):
            if not mask[l, h]:
                continue
            total += 1
            bb = boardings_by_line_band.get(ln)
            v = bb[h] if bb else 0.0
            if v < min_boardings:
                out.append((l, h))
    return out, total
