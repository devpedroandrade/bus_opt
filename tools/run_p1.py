"""P1 — Validar o cenário e medir o ruído. Um comando por estágio; cada um é retomável.

Uso (raiz do projeto; separador do classpath: ; no Windows e : no Linux):

    # ensaio completo SEM Java, com simulador sintético (confere o fluxo e o formato dos relatórios):
    python tools/run_p1.py all --mock --runs runs_mock

    # real, tudo de uma vez (ou estágio por estágio, na ordem abaixo):
    python tools/run_p1.py all --classpath "matsim-project.jar;libs/*" --stm-info-dir D:/.../scenario/STM_INFO \
        --seeds 1 2 3 4 5 6 7 8 9 10 --workers 2

ESTÁGIOS (o que cada um mede; saídas em <runs>/p1/)
  scenario     sem MATSim: valida plans/config/rede/STM_INFO e conta saídas por faixa      -> scenario.json
  demand       baseline em poucas sementes: embarques por faixa e por linha, genes sem
               efeito (R01), CVw e população-alvo N (R02)                                  -> demand.json
  determinism  mesmo indivíduo, mesma semente, 2 vezes em pastas separadas (R20)           -> determinism.json
  noise        5 soluções x S sementes: sd de Z1, score e usuários (G1; R02, R03)          -> noise.json
  convergence  baseline com lastIteration longo, com e sem desligar a inovação (R04)       -> convergence.json
  timing       (opcional) tempo por simulação em vários níveis de paralelismo (G3, R12)     -> timing_batches.jsonl
  report       junta tudo, aplica G1/G3 e escreve p1_report.md e p1_summary.json (sem simular)

RETOMADA: o cache de simulações é o do avaliador (``<runs>/<chave>/result.json``). Rodas já feitas na P0
com os MESMOS argumentos (config, --stm-info-dir, --iterations, semente) viram acertos de cache; o que
faltar é simulado. O relatório mostra o que está pendente. Reexecutar ``report`` com outros --delta,
--kappa, --search-R e --search-ref-seeds não simula nada.

Cuidados: --mock NÃO é o MATSim: os números do relatório mock não valem nada (o relatório se marca como mock).
"""
import argparse
import gzip
import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
from lxml import etree

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]

import extract_link_lengths                                                       # noqa: E402
import p1_analysis as A                                                           # noqa: E402
from decoder import Baseline                                                      # noqa: E402
from evaluator import (EvalConfig, EvaluationError, Evaluator, MatsimFailed,      # noqa: E402
                       PARSER, count_agents, find_events, load_link_lengths)      # noqa: E402,F401
from individual import Individual                                                 # noqa: E402

SOLUTIONS = ("baseline", "n_min", "n_max", "sem_forte", "sem_fraca")


# =====================================================================================
# Utilidades
# =====================================================================================
def _clean(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"não serializável: {type(o)}")


def jwrite(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=_clean, ensure_ascii=False))
    tmp.replace(path)


def jread(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def fmt(x, d=2, pct=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{100 * x:.{d}f}%" if pct else f"{x:.{d}f}"


# =====================================================================================
# Simulador sintético (SÓ para ensaiar o fluxo; não é o MATSim)
# =====================================================================================
class MockMatsim:
    """Escreve o que o MATSim escreveria (eventos por iteração, scorestats.csv, output_config.xml,
    matsim.log) a partir do schedule decodificado e do arquivo de plans, com ruído por semente.

    Modelo: cada agente prefere uma linha (sorteio por hash do id, peso = viagens da baseline); se a
    linha está desligada, 25% ficam sem atendimento e o resto escolhe outra; espera = próxima partida da
    linha; subpopulação 'student' replaneja (30% x 50%) enquanto a inovação está ligada. É determinístico
    por semente (``nondeterministic=True`` mistura o relógio para testar o ramo de não determinismo).
    """

    def __init__(self, base, nondeterministic=False):
        self.base, self.nondet = base, nondeterministic
        # peso por <transitLine> (agregado das rotas da linha) para sorteio de preferência
        w = np.array([sum(float(base.c0[r].sum()) for r in base.line_routes[ln]) for ln in base.lines], float) + 1e-9
        self.cum = np.cumsum(w / w.sum())

    @staticmethod
    def _u(s, salt=""):
        return int(hashlib.md5((salt + s).encode()).hexdigest()[:8], 16) / 2 ** 32

    def __call__(self, config_path, run_dir):
        run_dir = Path(run_dir)
        tree = etree.parse(str(config_path), PARSER)
        P = {(m.get("name"), p.get("name")): p.get("value") for m in tree.findall("module") for p in m.findall("param")}
        seed = int(P[("global", "randomSeed")])
        last = int(P[("controller", "lastIteration")])
        every = int(P.get(("controller", "writeEventsInterval"), last) or last)
        frac = float(P.get(("replanning", "fractionOfIterationsToDisableInnovation"),
                           P.get(("strategy", "fractionOfIterationsToDisableInnovation"), "inf")))
        out = Path(P[("controller", "outputDirectory")])
        out.mkdir(parents=True, exist_ok=True)

        deps = {}
        for ln in etree.parse(str(run_dir / "transitSchedule.xml"), PARSER).getroot().findall("transitLine"):
            for r in ln.iter("transitRoute"):
                for d in r.iter("departure"):
                    h, m, s = (int(x) for x in d.get("departureTime").split(":"))
                    deps.setdefault(ln.get("id"), []).append((h * 3600 + m * 60 + s, d.get("vehicleRefId"),
                                                              d.get("id"), r.get("id")))
        for v in deps.values():
            v.sort()
        agents = []
        for p in etree.parse(str(P[("plans", "inputPlansFile")]), PARSER).getroot().findall("person"):
            sub = (p.xpath("attributes/attribute[@name='subpopulation']/text()") or [""])[0]
            end = p.find("plan").find("activity").get("end_time")
            h, m, s = (int(x) for x in end.split(":"))
            agents.append((p.get("id"), sub, h * 3600 + m * 60 + s))
        lines = self.base.lines
        active = [i for i, ln in enumerate(lines) if ln in deps]
        choice = {}
        for pid, _, _ in agents:
            pref = int(np.searchsorted(self.cum, self._u(pid, "a")))
            if pref < len(lines) and lines[pref] in deps:
                choice[pid] = lines[pref]
            elif active and self._u(pid, "b") > 0.25:
                choice[pid] = lines[active[int(self._u(pid, "c") * len(active)) % len(active)]]
            else:
                choice[pid] = None
        shift = {pid: 0.0 for pid, _, _ in agents}
        score_rows = []
        for k in range(last + 1):
            rng = np.random.default_rng([seed, k] + ([time.time_ns() % 2 ** 31] if self.nondet else []))
            innov = k <= frac * last
            evs, waits, unserved = [], [], 0
            for pid, sub, t0 in agents:
                if innov and sub == "student" and rng.random() < 0.15:
                    shift[pid] = float(rng.normal(0, 420))
                ta = t0 + 600 + shift[pid] + float(rng.normal(0, 90))
                ln = choice[pid]
                nxt = next((d for d in deps.get(ln, []) if d[0] >= ta), None) if ln else None
                if nxt is None or nxt[0] - ta > 3600:
                    unserved += 1
                    evs.append((ta, f'<event time="{ta:.1f}" type="waitingForPt" agent="{pid}" atStop="s1" destinationStop="s2"/>'))
                    continue
                waits.append(nxt[0] - ta)
                evs.append((ta, f'<event time="{ta:.1f}" type="waitingForPt" agent="{pid}" atStop="s1" destinationStop="s2"/>'))
                evs.append((nxt[0] - 60, f'<event time="{nxt[0] - 60:.1f}" type="TransitDriverStarts" driverId="pt_{nxt[2]}" '
                                         f'vehicleId="{nxt[1]}" transitLineId="{ln}" transitRouteId="{nxt[3]}" departureId="{nxt[2]}"/>'))
                evs.append((nxt[0] + 5, f'<event time="{nxt[0] + 5:.1f}" type="PersonEntersVehicle" person="{pid}" vehicle="{nxt[1]}"/>'))
            evs.sort(key=lambda x: x[0])
            body = ['<?xml version="1.0" encoding="utf-8"?>', '<events version="1.0">'] + [e[1] for e in evs] + ["</events>"]
            if k % every == 0 or k == last:
                d = out / "ITERS" / f"it.{k}"
                d.mkdir(parents=True, exist_ok=True)
                with gzip.open(d / f"{k}.events.xml.gz", "wt", encoding="utf-8") as f:
                    f.write("\n".join(body))
            if k == last:
                with gzip.open(out / "output_events.xml.gz", "wt", encoding="utf-8") as f:
                    f.write("\n".join(body))
            w = np.array(waits) if waits else np.array([0.0])
            score = float(-(w.mean() / 60) * 0.9 - 8 - 30 * unserved / max(len(agents), 1) + rng.normal(0, 0.2))
            score_rows.append((k, score))
        (out / "scorestats.csv").write_text("iteration;avg_executed;avg_worst;avg_average;avg_best\n" +
                                            "\n".join(f"{k};{s:.4f};0;0;0" for k, s in score_rows) + "\n")
        (out / "output_config.xml").write_text(
            '<?xml version="1.0"?><config><module name="replanning">'
            f'<param name="fractionOfIterationsToDisableInnovation" value="{frac}"/></module></config>')
        (run_dir / "matsim.log").write_text("[STM_INFO] seed: n_routes=10 paradas, loading=10 paradas\n")


# =====================================================================================
# Execução com análise detalhada dos eventos
# =====================================================================================
class DetailRunner:
    """Envolve o runner do avaliador: depois que o MATSim termina (e ANTES da limpeza de ITERS/ e dos
    output_*.xml.gz), analisa os eventos e grava ``p1_detail.json`` (e ``p1_iters.json`` se ``per_iter``)
    na pasta da execução. Falha de análise não derruba a simulação (vai para ``p1_detail.err``)."""

    def __init__(self, inner, band_of, n_bands, per_iter=False):
        self.inner, self.band_of, self.n_bands, self.per_iter = inner, band_of, n_bands, per_iter

    def __call__(self, config_path, run_dir):
        self.inner(config_path, run_dir)
        run_dir = Path(run_dir)
        try:
            det = A.analyze_events(find_events(run_dir / "output"), self.band_of, self.n_bands)
            jwrite(run_dir / "p1_detail.json", det)
            if self.per_iter:
                jwrite(run_dir / "p1_iters.json", A.per_iteration_metrics(run_dir / "output", self.band_of, self.n_bands))
        except Exception as e:                                                # noqa: BLE001
            (run_dir / "p1_detail.err").write_text(repr(e))


class Ctx:
    """Tudo o que os estágios compartilham: argumentos, cenário e fábrica de avaliadores."""

    def __init__(self, args):
        self.a = args
        sc = Path(args.scenario)
        pick = lambda v, d: Path(v) if v else sc / d                           # noqa: E731
        self.schedule, self.vehicles = pick(args.schedule, "schedule.xml"), pick(args.vehicles, "vehicles.xml")
        self.network, self.plans = pick(args.network, "network.xml.gz"), pick(args.plans, "plans.xml")
        self.config, self.csv = pick(args.config, "config.xml"), pick(args.lengths, "link_lengths.csv")
        if not self.csv.exists():
            extract_link_lengths.main(str(self.network), str(self.schedule), str(self.csv))
        self.base = Baseline(self.schedule, self.vehicles)
        self.lengths = load_link_lengths(self.csv)
        self.runs = Path(args.runs)
        self.p1 = Path(args.out) if args.out else self.runs / "p1"
        self.p1.mkdir(parents=True, exist_ok=True)
        self._main = None

    def make_ev(self, runs_dir, *, last_iteration=None, extra=None, threads=None, per_iter=False):
        a = self.a
        stm = {f"STM.{a.stm_info_param}": str(Path(a.stm_info_dir).resolve())} if a.stm_info_dir else {}
        cfg = EvalConfig(
            classpath="mock.jar" if a.mock else a.classpath, java=a.java,
            jvm_args=(f"-Xmx{a.xmx}", "-Duser.language=en", "-Duser.country=US"),
            seed=a.seeds[0], baseline_seeds=tuple(a.seeds),
            last_iteration=last_iteration if last_iteration is not None else a.iterations,
            threads=threads if threads is not None else a.threads, timeout_s=a.timeout_h * 3600,
            extra_params={**stm, **(extra or {})}, metrics_source="events",
            config_beside_template=not a.mock)
        runner = MockMatsim(self.base, a.mock_nondeterministic) if a.mock else None
        ev = Evaluator(self.base, self.lengths, self.config, self.network, self.plans, runs_dir=runs_dir, cfg=cfg,
                       runner=runner)
        ev.runner = DetailRunner(ev.runner, self.base.band_of, self.base.H, per_iter=per_iter)
        return ev

    def ev_main(self):
        if self._main is None:
            self._main = self.make_ev(self.runs)
        return self._main


def load_detail(ev, y, n, seed):
    return jread(ev.runs_dir / ev.key(y, n, seed) / "p1_detail.json")


def run_sims(ctx, ev, tasks, stage, workers=None):
    """Roda ``tasks`` = [(nome, y, n, semente)] com ``workers`` threads. Falha DE UMA simulação vira
    registro (a busca segue); erro sistemático (EvaluationError) interrompe tudo. Devolve
    (resultados, falhas, lote); o lote (tempo de relógio / simulações novas) alimenta o custo (G3)."""
    workers = max(1, workers or ctx.a.workers)
    lock, done, total = threading.Lock(), [0], len(tasks)

    def one(t):
        name, y, n, seed = t
        t0 = time.time()
        try:
            sim, fresh = ev.simulate(y, n, seed)
            err = None
        except MatsimFailed as e:
            sim, fresh, err = None, False, str(e)
        with lock:
            done[0] += 1
            tag = "FALHOU" if err else ("nova " if fresh else "cache")
            print(f"  [{done[0]:3d}/{total}] {name:10s} semente {seed:5d}  {tag}  {time.time() - t0:7.1f}s", flush=True)
        return dict(sol=name, seed=seed, sim=sim, fresh=fresh, error=err, y=y, n=n)

    t0, out = time.time(), []
    ex = ThreadPoolExecutor(workers)
    futs = [ex.submit(one, t) for t in tasks]
    try:
        for f in as_completed(futs):
            out.append(f.result())
    except EvaluationError:
        for f in futs:
            f.cancel()
        raise
    finally:
        ex.shutdown(wait=True)
    batch = dict(stage=stage, workers=workers, n_total=total, n_fresh=sum(1 for o in out if o["fresh"]),
                 wall_s=round(time.time() - t0, 2), at=datetime.now().isoformat(timespec="seconds"))
    with open(ctx.p1 / "timing_batches.jsonl", "a") as fh:
        fh.write(json.dumps(batch) + "\n")
    return out, [o for o in out if o["error"]], batch


# =====================================================================================
# Estágio: scenario (estático)
# =====================================================================================
def stage_scenario(ctx):
    base = ctx.base
    ps = A.plans_summary(ctx.plans, base.band_of, base.H)
    cc = A.config_checks(ctx.config)
    from extract_link_lengths import link_lengths
    wanted = set(ps["link_ids"])
    found = link_lengths(str(ctx.network), wanted)
    missing = sorted(wanted - set(found))
    stm_dir = Path(ctx.a.stm_info_dir) if ctx.a.stm_info_dir else Path(ctx.a.scenario) / "STM_INFO"
    stm = {}
    for nm in ("stm_stop_routes.csv", "stm_stop_loading.csv"):
        p = stm_dir / nm
        stm[nm] = (max(0, len(p.read_text().splitlines()) - 1) if p.exists() else None)
    subs = set(ps["subpopulations"]) - {"(sem)"}
    mask = base.mask
    zero_bands = [h for h, c in enumerate(ps["departures_by_band"]) if c == 0]
    genes_no_dep = int(sum(mask[:, h].sum() for h in zero_bands))
    checks = [
        dict(name="agentes no plans", ok=ps["n_agents"] > 0, detail=f"{ps['n_agents']} agentes"),
        dict(name="subpopulações têm estratégia no config", ok=subs <= set(cc["strategy_subpopulations"]),
             detail=f"plans {sorted(subs)} / config {cc['strategy_subpopulations']}"),
        dict(name="atividades têm parâmetros de score", ok=set(ps["activity_types"]) <= set(cc["scored_activities"]),
             detail=f"plans {ps['activity_types']} / config {cc['scored_activities']}"),
        dict(name="links de casa/destino existem na rede", ok=not missing,
             detail="todos" if not missing else f"{len(missing)} ausentes (ex.: {missing[:3]})"),
        dict(name="STM_INFO com dados", ok=(all(v for v in stm.values()) if all(v is not None for v in stm.values()) else None),
             detail=f"{stm} em {stm_dir}"),
        dict(name="só modo pt nos legs", ok=set(ps["modes"]) <= {"pt"}, detail=str(ps["modes"])),
    ]
    out = dict(plans={k: v for k, v in ps.items() if k != "link_ids"}, config=cc, checks=checks,
               genes_per_band=[int(x) for x in mask.sum(axis=0)], genes_total=int(mask.sum()),
               bands_without_departures=zero_bands, genes_in_bands_without_departures=genes_no_dep)
    jwrite(ctx.p1 / "scenario.json", out)
    print(f"scenario: {ps['n_agents']} agentes, saídas {ps['departure_min_h']:.2f}h–{ps['departure_max_h']:.2f}h, "
          f"por faixa {ps['departures_by_band']}; genes em faixas sem saída: {genes_no_dep}/{int(mask.sum())}")
    for c in checks:
        print(f"  [{'ok' if c['ok'] else ('?' if c['ok'] is None else 'FALHA')}] {c['name']}: {c['detail']}")
    return out


# =====================================================================================
# Estágio: demand (embarques por faixa/linha, genes sem efeito, CVw, N)
# =====================================================================================
def stage_demand(ctx):
    a, ev, base = ctx.a, ctx.ev_main(), ctx.base
    y0, n0 = ev.y0, ev.n0
    seeds = a.seeds[:a.demand_seeds]
    per_seed, ev2 = [], None
    for s in seeds:
        ev.simulate(y0, n0, s)
        det = load_detail(ev, y0, n0, s)
        if det is None:                      # simulação veio do cache de antes da P1: refaz numa pasta à parte
            ev2 = ev2 or ctx.make_ev(ctx.p1 / "detail_runs")
            ev2.simulate(y0, n0, s)
            det = load_detail(ev2, y0, n0, s)
        if det is None:
            raise EvaluationError(f"sem p1_detail.json da baseline, semente {s}: veja p1_detail.err na pasta da execução")
        per_seed.append(dict(seed=s, **{k: v for k, v in det.items() if k not in ("fp_set", "fp_seq")}))
    H = base.H
    bands = np.mean([[b["boardings"] for b in d["by_band"]] for d in per_seed], axis=0)
    line_names = sorted({ln for d in per_seed for ln in d["by_line"]})
    by_line = {ln: dict(boardings=float(np.mean([d["by_line"].get(ln, {}).get("boardings", 0) for d in per_seed])),
                        by_band=np.mean([d["by_line"].get(ln, {}).get("by_band", [0] * H) for d in per_seed], axis=0).tolist())
               for ln in line_names}
    route_names = sorted({rt for d in per_seed for rt in d.get("by_route", {})})
    by_route = {rt: dict(boardings=float(np.mean([d.get("by_route", {}).get(rt, {}).get("boardings", 0) for d in per_seed])),
                         by_band=np.mean([d.get("by_route", {}).get(rt, {}).get("by_band", [0] * H) for d in per_seed], axis=0).tolist())
                for rt in route_names}
    unmapped = float(np.mean([d["by_line"].get("?", {}).get("boardings", 0) / max(d["n_boardings"], 1) for d in per_seed]))
    mapping_ok = unmapped <= 0.05           # embarques sem rota/linha: faltou TransitDriverStarts
    boardings_map = {rt: v["by_band"] for rt, v in by_route.items()} if by_route else {
        base.routes[r].route_id: by_line.get(base.routes[r].line_id, {}).get("by_band", [0] * H)
        for r in range(base.R)
    }
    inert, total = A.inert_genes(base.mask, boardings_map, base.route_ids, a.min_boardings)
    if not mapping_ok:                      # sem mapa embarque->rota TODOS os genes pareceriam inertes: não conclui
        inert = []
    n_free = n0.copy()
    for r, h in inert:
        n_free[r, h] = ev.n_min[r, h]
    z2_base, z2_free = ev.static(y0, n0)["z2_km"], ev.static(y0, n_free)["z2_km"]
    cv_list = [d["cv_w"] for d in per_seed if d["cv_w"] is not None]
    pooled = np.concatenate([np.asarray(d["waits_s"]) for d in per_seed])
    cv_w = float(np.mean(cv_list)) if cv_list else None
    mean_boardings = float(np.mean([d["n_boardings"] for d in per_seed]))
    out = dict(
        seeds=seeds, per_seed=[{k: v for k, v in d.items() if k != "waits_s"} for d in per_seed],
        boardings_by_band=bands.tolist(),
        share_by_band=(bands / bands.sum()).tolist() if bands.sum() else None,
        line_mapping_ok=mapping_ok, unmapped_share=unmapped,
        by_line=by_line, by_route=by_route, unserved_mean=float(np.mean([d["unserved"] for d in per_seed])),
        inert_genes=[[int(r), int(h)] for r, h in inert],
        inert_genes_named=[[base.route_ids[r], int(h)] for r, h in inert],
        genes_total=total, min_boardings=a.min_boardings, z2_baseline_km=z2_base, z2_inert_at_min_km=z2_free,
        z2_free_gain_pct=(100 * (z2_base - z2_free) / z2_base if (z2_base and mapping_ok) else None),
        cv_w=cv_w, cv_w_pooled=(float(pooled.std(ddof=1) / pooled.mean()) if pooled.size > 1 and pooled.mean() else None),
        n_agents=ev.n_agents, boardings_mean=mean_boardings,
        n_required=A.required_n(cv_w, a.eps, a.conf), eps=a.eps,
        eps_achieved=A.achieved_eps(mean_boardings, cv_w, a.conf))
    jwrite(ctx.p1 / "demand.json", out)
    print(f"demand: embarques por faixa {np.round(bands, 1).tolist()} | genes sem efeito {len(inert)}/{total} | "
          f"CVw={fmt(cv_w)} -> N >= {out['n_required']} (hoje {mean_boardings:.0f} embarques)")
    return out


# =====================================================================================
# Estágio: determinism
# =====================================================================================
def stage_determinism(ctx):
    a = ctx.a
    seed = a.seeds[0]

    def pair(tag, threads):
        res = []
        for t in ("a", "b"):
            ev = ctx.make_ev(ctx.p1 / f"det{tag}_{t}", threads=threads)
            y0, n0 = ev.y0, ev.n0
            sim, _ = ev.simulate(y0, n0, seed)
            res.append(dict(sim=sim, detail=load_detail(ev, y0, n0, seed)))
        return A.compare_runs(*res)

    main = pair("", a.threads)
    out = dict(seed=seed, threads=a.threads, default=main)
    ok = main["identical_metrics"] and (not main["events_compared"] or main["identical_event_set"])
    out["deterministic"] = bool(ok)
    if not ok:
        print("determinism: DIFERENTE com o nº de threads do config; isolando a causa com threads=1 ...")
        out["single_thread"] = pair("1", 1)
        s1 = out["single_thread"]
        out["deterministic_single_thread"] = bool(s1["identical_metrics"] and (not s1["events_compared"] or s1["identical_event_set"]))
    print(f"determinism: métricas idênticas={main['identical_metrics']} | eventos (conjunto)={main['identical_event_set']} | "
          f"eventos (ordem)={main['identical_event_order']}")
    jwrite(ctx.p1 / "determinism.json", out)
    return out


# =====================================================================================
# Estágio: noise
# =====================================================================================
def build_solutions(ev, route_boardings=None):
    """5 soluções do guia: baseline, n mínimo, n máximo, sem a rota mais forte, sem a mais fraca.
    Forte/fraca = embarques medidos na baseline (se houver demand.json) ou partidas da baseline."""
    b = ev.base
    y0, n0 = ev.y0.copy(), ev.n0.copy()
    c0 = b.c0.sum(axis=1)
    sc = np.array([route_boardings.get(rid, 0.0) for rid in b.route_ids]) if route_boardings else c0
    order = np.lexsort((c0, sc))
    weak, strong = int(order[0]), int(order[-1])
    ones = np.ones(b.R, int)
    y_strong, y_weak = y0.copy(), y0.copy()
    y_strong[strong] = 0
    y_weak[weak] = 0
    sols = {
        "baseline": (y0, n0),
        "n_min": (ones, np.where(b.mask, ev.n_min, 0).astype(int)),
        "n_max": (ones, np.where(b.mask, b.n_max[:, None], 0).astype(int)),
        "sem_forte": (y_strong, n0),
        "sem_fraca": (y_weak, n0),
    }
    for y, n in sols.values():
        Individual(y, n).validate(n_max=b.n_max, r_min=0, r_max=b.R, n_min=0, mask=b.mask)
    meta = {"sem_forte": b.route_ids[strong], "sem_fraca": b.route_ids[weak]}
    return sols, meta


def stage_noise(ctx):
    a, ev = ctx.a, ctx.ev_main()
    dem = jread(ctx.p1 / "demand.json")
    rb = None
    if dem:
        if dem.get("by_route"):
            rb = {rt: v["boardings"] for rt, v in dem["by_route"].items()}
        elif dem.get("by_line"):
            rb = {r.route_id: dem["by_line"].get(r.line_id, {}).get("boardings", 0.0) for r in ev.base.routes}
    sols, meta = build_solutions(ev, rb)
    tasks = [(s, *sols[s], seed) for seed in a.seeds for s in SOLUTIONS]
    print(f"noise: {len(SOLUTIONS)} soluções x {len(a.seeds)} sementes = {len(tasks)} simulações, {a.workers} em paralelo "
          f"(linha forte={meta['sem_forte']}, fraca={meta['sem_fraca']})")
    res, fails, batch = run_sims(ctx, ev, tasks, "noise")
    rows = []
    for o in sorted(res, key=lambda o: (o["sol"], o["seed"])):
        if o["error"]:
            continue
        s = o["sim"]
        det = load_detail(ev, o["y"], o["n"], o["seed"]) or {}
        rows.append(dict(sol=o["sol"], seed=o["seed"], avg_wait=s["avg_wait"], avg_score=s["avg_score"],
                         pt_users=s["pt_users"], n_agents=s["n_agents"], n_boardings=s["n_boardings"],
                         unserved=det.get("unserved"), runtime_s=s.get("runtime_s")))
    static = {}
    for nm, (y, n) in sols.items():
        st = ev.static(y, n)
        static[nm] = dict(r_active=st["r_active"], z2_km=st["z2_km"], headway_max_min=st["headway_max_s"] / 60,
                          n_departures=st["n_departures"], y=y.tolist(), n_eff=np.where(ev.base.mask, y[:, None] * n, 0).tolist())
    out = dict(seeds=a.seeds, solutions=static, meta=meta, rows=rows, n_expected=len(tasks),
               failures=[dict(sol=f["sol"], seed=f["seed"], error=f["error"]) for f in fails], batch=batch)
    jwrite(ctx.p1 / "noise.json", out)
    with open(ctx.p1 / "noise_rows.csv", "w") as fh:
        fh.write("sol,seed,avg_wait_min,avg_score,pt_users,n_agents,n_boardings,unserved,runtime_s\n")
        for r in rows:
            fh.write(",".join(str(r[k]) for k in ("sol", "seed", "avg_wait", "avg_score", "pt_users", "n_agents",
                                                  "n_boardings", "unserved", "runtime_s")) + "\n")
    print(f"noise: {len(rows)}/{len(tasks)} simulações ok, {len(fails)} falhas; {batch['n_fresh']} novas em {batch['wall_s']:.0f}s")
    return out


# =====================================================================================
# Estágio: convergence
# =====================================================================================
def stage_convergence(ctx):
    a = ctx.a
    seeds = a.seeds[:a.conv_seeds]
    frac = a.innovation_frac
    variants = {"as_is": {}, f"cut{int(round(100 * frac))}":
                {f"{a.innovation_module}.fractionOfIterationsToDisableInnovation": str(frac)}}
    runs, effective, failures = [], {}, []
    for name, extra in variants.items():
        ev = ctx.make_ev(ctx.p1 / f"conv_{name}", last_iteration=a.conv_iterations,
                         extra={**extra, "controller.writeEventsInterval": "1"}, per_iter=True)
        print(f"convergence [{name}]: {len(seeds)} sementes x {a.conv_iterations} iterações")
        res, fails, _ = run_sims(ctx, ev, [(name, ev.y0, ev.n0, s) for s in seeds], f"convergence_{name}")
        failures += [dict(variant=name, seed=f["seed"], error=f["error"]) for f in fails]
        for o in sorted(res, key=lambda o: o["seed"]):
            if o["error"]:
                continue
            rd = ev.runs_dir / ev.key(o["y"], o["n"], o["seed"])
            series = jread(rd / "p1_iters.json")
            if not series:
                failures.append(dict(variant=name, seed=o["seed"], error="sem p1_iters.json (veja p1_detail.err)"))
                continue
            runs.append(dict(variant=name, seed=o["seed"], series=series))
            effective[name] = A.read_effective_param(rd / "output", "fractionOfIterationsToDisableInnovation")
    conv = A.convergence_analysis(runs)
    rec = A.recommend_convergence(conv, ctx.ev_main()._last_iteration())
    cut = next(v for v in variants if v != "as_is")
    want = frac
    got = effective.get(cut)
    param_ok = None
    if got is not None:
        try:
            param_ok = abs(float(got) - want) < 1e-9
        except ValueError:
            param_ok = False
    out = dict(seeds=seeds, iterations=a.conv_iterations, variants=list(variants), analysis=conv, recommendation=rec,
               effective_param=effective, cut_variant=cut, cut_param_effective=param_ok, failures=failures,
               series=[dict(variant=r["variant"], seed=r["seed"], series=r["series"]) for r in runs])
    jwrite(ctx.p1 / "convergence.json", out)
    with open(ctx.p1 / "convergence.csv", "w") as fh:
        fh.write("variant,seed,it,z1_min,score,pt_users,boardings,unserved\n")
        for r in runs:
            for p in r["series"]:
                fh.write(f"{r['variant']},{r['seed']},{p['it']},{p['z1']},{p['score']},{p['users']},{p['boardings']},{p['unserved']}\n")
    print(f"convergence: recomendação {rec}")
    if param_ok is False or (param_ok is None and got is None):
        print("  ATENÇÃO: não consegui confirmar o parâmetro no output_config.xml "
              f"(lido: {got!r}); confira --innovation-module e o nome do módulo no seu MATSim.")
    return out


# =====================================================================================
# Estágio: timing (opcional)
# =====================================================================================
def stage_timing(ctx):
    a = ctx.a
    levels = a.timing_workers or [a.workers]
    for w in levels:
        ev = ctx.make_ev(ctx.p1 / "timing_runs")
        seeds = [9000 + 100 * w + i for i in range(max(4, 2 * w))]
        print(f"timing: {len(seeds)} simulações da baseline com {w} em paralelo")
        _, _, b = run_sims(ctx, ev, [("baseline", ev.y0, ev.n0, s) for s in seeds], "timing", workers=w)
        print(f"  {b['n_fresh']} novas em {b['wall_s']:.0f}s -> {b['wall_s'] / max(b['n_fresh'], 1):.1f}s por simulação")


# =====================================================================================
# Relatório e portões
# =====================================================================================
def _batches(ctx):
    p = ctx.p1 / "timing_batches.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def build_summary(ctx):
    a = ctx.a
    scen, dem, det = jread(ctx.p1 / "scenario.json"), jread(ctx.p1 / "demand.json"), jread(ctx.p1 / "determinism.json")
    noi, conv = jread(ctx.p1 / "noise.json"), jread(ctx.p1 / "convergence.json")
    batches = _batches(ctx)
    S = dict(generated=datetime.now().isoformat(timespec="seconds"), mock=a.mock,
             params=dict(delta=a.delta, kappa=a.kappa, search_R=a.search_R, search_ref_seeds=a.search_ref_seeds, conf=a.conf,
                         eps=a.eps, budget_h=a.budget_h, workers=a.workers, seeds=a.seeds),
             scenario=scen, demand=dem, determinism=det, convergence=conv)
    # ---- ruído (G1)
    nz = None
    if noi and noi["rows"]:
        nz = A.analyze_noise(noi["rows"], delta=a.delta, kappa=a.kappa, r=a.search_R, k_ref=a.search_ref_seeds, conf=a.conf)
        nz["n_rows"], nz["n_expected"], nz["failures"], nz["meta"] = len(noi["rows"]), noi["n_expected"], noi["failures"], noi["meta"]
        nz["static"] = {k: {x: v[x] for x in ("r_active", "z2_km", "headway_max_min")} for k, v in noi["solutions"].items()}
    S["noise"] = nz
    g1 = dict(status="pendente", detail="rode o estágio noise")
    if nz and "error" in nz:
        g1 = dict(status="pendente", detail=nz["error"])
    elif nz:
        st = nz["status"]
        g1 = dict(status={"ok": "passa", "limitrofe": "limítrofe", "falha": "falha"}[st],
                  detail=f"razão ruído/tolerância máxima = {fmt(nz['worst_ratio'])} (solução {nz['worst_solution']}) com "
                         f"R={a.search_R} semente(s) por candidato e referência de {a.search_ref_seeds} sementes; "
                         f"< 0,6 passa, 0,6–1 limítrofe, >= 1 falha")
        if nz.get("seed_invariant"):
            g1["detail"] = ("passa SEM ruído de semente: Z1, score e usuários são idênticos em todas as sementes de todas as "
                            "soluções (sd = 0). Confirme no output_config.xml que a semente chega ao MATSim; vale para ESTE "
                            "cenário e deve ser medido de novo se a demanda ou o config mudarem")
    S["G1"] = g1
    # ---- custo (G3)
    runtimes = [r["runtime_s"] for r in (noi["rows"] if noi else []) if r.get("runtime_s") is not None]
    eff = A.effective_seconds([b for b in batches if b["stage"] in ("noise", "timing")], a.workers) or \
        A.effective_seconds([b for b in batches if b["stage"] in ("noise", "timing")])
    ts = A.timing_stats(runtimes)
    hours = A.project_hours(eff)
    by_w = {}
    for b in batches:
        if b["stage"] in ("noise", "timing") and b["n_fresh"] > 0:
            by_w.setdefault(b["workers"], []).append(b)
    speed = {w: A.effective_seconds(bs) for w, bs in sorted(by_w.items())}
    S["timing"] = dict(per_sim=ts, effective_s_per_sim=eff, hours=hours, effective_by_workers=speed)
    real = next((v for k, v in hours.items() if k.startswith("realista")), None)
    if eff is None or ts is None:
        S["G3"] = dict(status="pendente", detail="sem simulações novas medidas (todas vieram do cache?). Rode `timing` "
                                                 "ou o estágio noise numa pasta vazia.")
    else:
        ok = real is not None and real <= a.budget_h
        S["G3"] = dict(status="passa" if ok else "falha",
                       detail=f"{eff:.1f}s de relógio por simulação ({a.workers} em paralelo) -> plano realista "
                              f"≈ {fmt(real, 0)} h contra o orçamento de {a.budget_h:.0f} h (--budget-h)")
    # ---- R01
    if dem and not dem.get("line_mapping_ok", True):
        S["R01"] = dict(status="inconclusivo",
                        detail=f"{fmt(dem['unmapped_share'], 0, pct=True)} dos embarques sem linha: o TransitDriverStarts não veio "
                               "como esperado (atributos vehicleId e transitLineId). A contagem por faixa vale; a por linha, não")
    elif dem:
        k, tot = len(dem["inert_genes"]), dem["genes_total"]
        S["R01"] = dict(status="confirmado" if k else "ok",
                        detail=f"{k} de {tot} genes sem embarque médio >= {dem['min_boardings']:g} na baseline "
                               f"(só mexem em Z2); reduzi-los ao mínimo corta Z2 em {fmt(dem['z2_free_gain_pct'], 1)}%")
    else:
        S["R01"] = dict(status="pendente", detail="rode o estágio demand")
    # ---- R20
    if det:
        if det["deterministic"]:
            S["R20"] = dict(status="passa", detail="mesmo indivíduo e semente reproduzem métricas e eventos")
        elif det.get("deterministic_single_thread"):
            S["R20"] = dict(status="atenção", detail="não reproduz com o nº de threads do config, mas reproduz com threads=1: "
                                                     "use numberOfThreads=1 por JVM e paralelize entre JVMs")
        else:
            S["R20"] = dict(status="falha", detail="não reproduz nem com threads=1: o ruído existe mesmo com a semente fixa; "
                                                   "inclua-o no ruído e use R >= 3 na reavaliação")
    else:
        S["R20"] = dict(status="pendente", detail="rode o estágio determinism")
    # ---- R04
    if conv and conv.get("recommendation"):
        r = conv["recommendation"]
        S["R04"] = dict(status="medido", detail=f"variante recomendada: {r['variant']}; estabiliza na iteração "
                                                f"{fmt(r['stabilization_it'], 0)}; ρ={fmt(r['rho'])}")
    else:
        S["R04"] = dict(status="pendente", detail="rode o estágio convergence")
    # ---- decisões
    d = {}
    if nz and "error" not in nz:
        d["R"] = 1 if nz["status"] == "ok" else nz["r_recommended"]
        d["R_note"] = ("R=1: sem ruído de semente, reavaliar com sementes novas devolve os mesmos valores" if nz.get("seed_invariant") else
                       "R=1 na busca" if nz["status"] == "ok" else
                       ("sem R que resolva: a referência já é ruidosa demais; aumente as sementes da baseline"
                        if nz["r_recommended"] is None else f"média de {nz['r_recommended']} sementes por candidato"))
        d["delta_min_R1"], d["kappa_max_R1"] = nz["grid"]["1"]["delta_min"], nz["grid"]["1"]["kappa_max"]
    if dem:
        d["N_required"], d["N_now"], d["cv_w"] = dem["n_required"], dem["boardings_mean"], dem["cv_w"]
    if conv and conv.get("recommendation"):
        d["convergence"] = conv["recommendation"]
    S["decisions"] = d
    S["checklist"] = [
        ("Estudo de demanda por faixa (R01)", "feito" if dem else "pendente"),
        ("Validação estática do cenário", "feito" if scen else "pendente"),
        ("Tempo por simulação (mediana, P90) e custo (G3)", "feito" if ts else "pendente"),
        ("Determinismo: mesmo indivíduo, mesma semente (R20)", "feito" if det else "pendente"),
        ("Desvio de Z1, score e usuários, 5 soluções x sementes (G1)",
         "feito" if nz and nz.get("n_rows") == nz.get("n_expected") else ("parcial" if nz else "pendente")),
        ("δ, κ, R calculados com o ruído medido (R02, R03)", "feito" if nz and "error" not in nz else "pendente"),
        ("População-alvo N com CVw medido (R02)", "feito" if dem and dem.get("n_required") else "pendente"),
        ("Convergência do replanejamento (R04)", "feito" if conv and conv.get("recommendation") else "pendente"),
    ]
    return S


def _tbl(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def render_report(S, ctx_args):
    a = ctx_args
    L = ["# P1 — Validar o cenário e medir o ruído", ""]
    L.append(f"Gerado em {S['generated']}." + (" **MOCK: simulador sintético, os números não valem nada.**" if S["mock"] else ""))
    L += ["", "## Portões e riscos", ""]
    icon = {"passa": "✅", "ok": "✅", "falha": "❌", "limítrofe": "⚠️", "atenção": "⚠️", "confirmado": "❌",
            "pendente": "⏳", "medido": "📏", "inconclusivo": "❓"}
    rows = [("G1 ruído < tolerâncias", S["G1"]), ("G3 custo viável", S["G3"]), ("R01 genes sem efeito", S["R01"]),
            ("R20 determinismo", S["R20"]), ("R04 convergência", S["R04"])]
    L.append(_tbl(["Item", "Resultado", "Evidência"], [(n, f"{icon.get(v['status'], '')} {v['status']}", v["detail"]) for n, v in rows]))
    L += ["", "## Checklist da P1", ""]
    L += [f"- [{'x' if s == 'feito' else ' '}] {n} ({s})" for n, s in S["checklist"]]
    sc = S["scenario"]
    if sc:
        p = sc["plans"]
        L += ["", "## 1. Cenário (validação estática)", "",
              f"{p['n_agents']} agentes ({p['subpopulations']}), saídas de casa entre {fmt(p['departure_min_h'])} h e "
              f"{fmt(p['departure_max_h'])} h; saídas por faixa {p['departures_by_band']}; "
              f"{fmt(p['top_destination_share'], 0, pct=True)} vão ao mesmo destino ({p['n_destinations']} destinos distintos). "
              f"Genes por faixa: {sc['genes_per_band']}; em faixas sem nenhuma saída: {sc['genes_in_bands_without_departures']} "
              f"de {sc['genes_total']}.", ""]
        L.append(_tbl(["Verificação", "OK?", "Detalhe"], [(c["name"], {True: "✅", False: "❌", None: "❓"}[c["ok"]], c["detail"]) for c in sc["checks"]]))
    dm = S["demand"]
    if dm:
        L += ["", "## 2. Demanda por faixa, genes sem efeito (R01) e população-alvo (R02)", "",
              f"Embarques médios por faixa (baseline, {len(dm['seeds'])} sementes): {[round(x, 1) for x in dm['boardings_by_band']]}; "
              f"sem atendimento: {fmt(dm['unserved_mean'], 1)} por execução.", ""]
        L.append(_tbl(["Linha", "Embarques (média)", "por faixa"], [(ln, fmt(v["boardings"], 1), [round(x, 1) for x in v["by_band"]]) for ln, v in sorted(dm["by_line"].items())]))
        L += ["", f"Genes sem efeito (linha, faixa): {dm['inert_genes_named']}. Com eles no mínimo viável, Z2 vai de "
                  f"{fmt(dm['z2_baseline_km'], 1)} km para {fmt(dm['z2_inert_at_min_km'], 1)} km ({fmt(dm['z2_free_gain_pct'], 1)}%) sem mexer em Z1.", "",
              f"CVw (desvio/média da espera por embarque) = {fmt(dm['cv_w'])}. Para erro relativo de {fmt(dm['eps'], 0, pct=True)} "
              f"na espera média com {fmt(a.conf, 0, pct=True)} de confiança: **N >= {dm['n_required']} embarques**; "
              f"hoje há {fmt(dm['boardings_mean'], 0)} (erro relativo atual ≈ {fmt(dm['eps_achieved'], 0, pct=True)}). "
              "O cálculo mede a representatividade da amostra, não o ruído do simulador (seção 3)."]
    nz = S["noise"]
    if nz and "error" not in nz:
        L += ["", "## 3. Ruído entre sementes (G1)", ""]
        rows = []
        for s, t in nz["table"].items():
            pr = nz["per_solution"].get(s, {})
            rows.append((s, t["n"], f"{fmt(t['z1']['mean'])} ± {fmt(t['z1']['sd'])}", f"{fmt(t['score']['mean'])} ± {fmt(t['score']['sd'])}",
                         f"{fmt(t['users']['mean'], 1)} ± {fmt(t['users']['sd'], 2)}", fmt(pr.get("score_ratio")), fmt(pr.get("coverage_ratio")),
                         pr.get("r_needed_score", "—"), pr.get("r_needed_coverage", "—")))
        L.append(_tbl(["Solução", "n", "Z1 (min)", "score", "usuários", "razão score", "razão cobertura", "R p/ score", "R p/ cobertura"], rows))
        if nz.get("seed_invariant"):
            L += ["", "**Nenhuma métrica varia com a semente** (sd = 0 em todas as soluções). A incerteza que sobra é a da amostra de "
                      "agentes (CVw, seção 2), não a do simulador. Confirme que a semente chega ao MATSim (output_config.xml) e "
                      "meça de novo se a demanda ou o config mudarem."]
        m = nz["margins"]
        L += ["", f"Margens: score {fmt(m['score'])} (δ={a.delta:g}·|{fmt(m['ref_score'])}|); cobertura {fmt(m['users'], 2)} usuário(s) "
                  f"(κ={a.kappa:g}; resolução de {fmt(m['coverage_resolution_pp'], 1)} p.p. por usuário, tolera perder {m['tolerated_user_losses']}).",
              "", "Tolerâncias mínimas para a baseline não ser rejeitada só por ruído (pior solução), com referência de "
                  f"{a.search_ref_seeds} sementes:", ""]
        L.append(_tbl(["R (sementes por candidato)", "δ mínimo", "κ máximo", "falsa rejeição da baseline (empírica)"],
                      [(r, fmt(g["delta_min"], 1, pct=True), fmt(g["kappa_max"], 1, pct=True),
                        fmt(nz["baseline_false_reject"][r]["any"], 1, pct=True) if nz["baseline_false_reject"][r] else "n/d (poucas sementes)")
                       for r, g in nz["grid"].items()]))
        crn = nz["crn"]
        c1 = crn.get("avg_wait", {})
        L += ["", f"Resolução de Z1: com o sd agrupado de {fmt(nz['z1_sd_pooled'])} min, a menor diferença detectável entre duas soluções é "
                  f"{fmt(nz['z1_mde']['1'])} min com R=1, {fmt(nz['z1_mde']['3'])} com R=3 e {fmt(nz['z1_mde']['5'])} com R=5 (poder 80%).",
              f"Números aleatórios comuns: correlação média da semente entre soluções {fmt(c1.get('mean_corr'))} em Z1 "
              f"(razão de variâncias da diferença {fmt(c1.get('mean_var_ratio'))}; < 1 e correlação alta = comparar na mesma semente reduz o ruído)."]
        if nz.get("failures"):
            L += ["", f"⚠ {len(nz['failures'])} simulação(ões) falharam: {nz['failures'][:3]}"]
        if nz["n_rows"] != nz["n_expected"]:
            L += ["", f"⚠ ruído parcial: {nz['n_rows']} de {nz['n_expected']} simulações. Rode `noise` de novo (só falta o que não está no cache)."]
    cv = S["convergence"]
    if cv and cv.get("analysis"):
        L += ["", "## 4. Convergência do replanejamento (R04)", ""]
        rows = []
        for var, res in cv["analysis"].items():
            for key, m in res.get("metrics", {}).items():
                rows.append((var, key, fmt(m["by_window"].get("1", {}).get("between_sd"), 3), fmt(m["by_window"].get("3", {}).get("between_sd"), 3),
                             fmt(m["by_window"].get("5", {}).get("between_sd"), 3), fmt(m["within_sd_tail"], 3), fmt(m["rho"]),
                             fmt(m["stabilization_it"], 0)))
        L.append(_tbl(["variante", "métrica", "sd entre sementes (última it.)", "(média 3 últimas)", "(média 5 últimas)",
                       "sd dentro da execução (5 últimas)", "ρ", "estabiliza na it."], rows))
        r = cv["recommendation"]
        L += ["", f"Regra: escolhe-se o corte de inovação se reduz o sd entre sementes a <= 80% do original; lastIteration = 1,2 × iteração de "
                  f"estabilização; média das últimas 5 iterações se ρ >= 0,5. Resultado: variante **{r['variant']}**, "
                  f"lastIteration ≈ {r['last_iteration']} (o template usa {r['template_last_iteration']}; o estudo rodou {r['studied_iterations']} iterações), "
                  f"média das últimas {r['average_last']}. Base da escolha: {r.get('basis', 'sd entre sementes')}."]
        if r.get("note"):
            L += ["", f"⚠ {r['note']}."]
        pe = cv.get("cut_param_effective")
        L += ["", {True: "Parâmetro de inovação confirmado no output_config.xml.", False: "⚠ O parâmetro de inovação NÃO aparece com o valor pedido no output_config.xml.",
                   None: "⚠ Não consegui ler o parâmetro no output_config.xml; confirme à mão."}[pe]]
    t = S["timing"]
    if t.get("per_sim"):
        ps = t["per_sim"]
        L += ["", "## 5. Tempo e custo (G3)", "",
              f"Por simulação (relógio, sob o paralelismo usado): mediana {fmt(ps['median_s'], 1)} s, P90 {fmt(ps['p90_s'], 1)} s, máximo {fmt(ps['max_s'], 1)} s "
              f"({ps['n']} simulações). Custo efetivo (relógio ÷ simulações novas): {fmt(t['effective_s_per_sim'], 1)} s."]
        if t["hours"]:
            L += ["", _tbl(["Plano", "Horas de relógio"], [(k, fmt(v, 0)) for k, v in t["hours"].items()])]
        if len(t["effective_by_workers"]) > 1:
            L += ["", "Custo efetivo por nível de paralelismo: " + ", ".join(f"{w} em paralelo = {fmt(v, 1)} s" for w, v in t["effective_by_workers"].items())]
        L += ["", "Cada JVM usa ~8 GB (-Xmx): confirme a memória antes de subir --workers."]
    d = S["decisions"]
    L += ["", "## 6. Valores calculados para fixar na P2", ""]
    if "R" in d:
        L.append(f"- Sementes por candidato (R): {d['R'] if d['R'] is not None else 'sem solução'} ({d['R_note']}).")
        L.append(f"- Com R=1 e referência de {a.search_ref_seeds} sementes: δ >= {fmt(d['delta_min_R1'], 1, pct=True)} (hoje {fmt(a.delta, 1, pct=True)}) e "
                 f"κ <= {fmt(d['kappa_max_R1'], 1, pct=True)} (hoje {fmt(a.kappa, 1, pct=True)}).")
    if "N_required" in d:
        L.append(f"- População-alvo: N >= {d['N_required']} embarques com CVw={fmt(d['cv_w'])} (hoje {fmt(d['N_now'], 0)}).")
    if d.get("convergence"):
        c = d["convergence"]
        L.append(f"- Convergência: variante {c['variant']}, lastIteration ≈ {c['last_iteration']}, média das últimas {c['average_last']}.")
    if not d:
        L.append("- (nada medido ainda)")
    L += ["", "## 7. O que fazer agora", ""]
    todo = []
    for n, s in S["checklist"]:
        if s != "feito":
            todo.append(f"Falta: {n}.")
    if S["G1"]["status"] in ("falha", "limítrofe") and nz and "error" not in nz:
        todo.append(f"G1 {S['G1']['status']}: ou R={nz['r_recommended']} sementes por candidato, ou δ >= {fmt(nz['grid']['1']['delta_min'], 1, pct=True)} e "
                    f"κ <= {fmt(nz['grid']['1']['kappa_max'], 1, pct=True)} com R=1, ou mais agentes (N acima). Decida e fixe no EvalConfig.")
    if S["R01"]["status"] == "confirmado":
        todo.append("R01 confirmado: decida (a) demanda de dia inteiro ou (b) escopo restrito à faixa com demanda, e declare no texto.")
    if S["G3"]["status"] == "falha":
        todo.append("G3 falhou: reduza execuções ou N_sim, ou adote um algoritmo assistido por substituto (SG-NSGA-II ou SG-MOEA/D) como método principal (guia, G3).")
    if S["R20"]["status"] in ("atenção", "falha"):
        todo.append("R20: ver detalhe acima antes de fixar R.")
    todo.append("Se tudo estiver decidido: fechar o portão G1 e seguir para a P2 (R01, R05, R06, R07, R08, R13).")
    L += [f"{i}. {x}" for i, x in enumerate(todo, 1)]
    return "\n".join(L) + "\n"


def stage_report(ctx):
    S = build_summary(ctx)
    jwrite(ctx.p1 / "p1_summary.json", S)
    (ctx.p1 / "p1_report.md").write_text(render_report(S, ctx.a), encoding="utf-8")
    print(f"relatório: {ctx.p1 / 'p1_report.md'}")
    for k in ("G1", "G3", "R01", "R20", "R04"):
        print(f"  {k}: {S[k]['status']} — {S[k]['detail']}")
    return S


# =====================================================================================
# CLI
# =====================================================================================
STAGES = ("scenario", "demand", "determinism", "noise", "convergence", "timing", "report")


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=STAGES + ("all",), help="estágio (all = todos, exceto timing sem --timing-workers)")
    p.add_argument("--scenario", default="scenario")
    for k, v in dict(schedule="schedule.xml", vehicles="vehicles.xml", config="config.xml", network="network.xml.gz",
                     plans="plans.xml").items():
        p.add_argument(f"--{k}", default=None, help=f"padrão: <scenario>/{v}")
    p.add_argument("--lengths", default=None, help="padrão: <scenario>/link_lengths.csv")
    p.add_argument("--runs", default="runs", help="cache de simulações (o mesmo da P0)")
    p.add_argument("--out", default=None, help="saídas da P1 (padrão: <runs>/p1)")
    p.add_argument("--classpath", default="", help="obrigatório sem --mock")
    p.add_argument("--java", default="java")
    p.add_argument("--xmx", default="8g")
    p.add_argument("--iterations", type=int, default=None, help="controller.lastIteration da busca (padrão: o do template)")
    p.add_argument("--threads", type=int, default=None, help="global.numberOfThreads")
    p.add_argument("--timeout-h", type=float, default=3.0)
    p.add_argument("--stm-info-dir", default=None)
    p.add_argument("--stm-info-param", default="stmInfoDir")
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 11)), help="sementes do estudo de ruído (10)")
    p.add_argument("--workers", type=int, default=1, help="simulações em paralelo (cada JVM usa ~8 GB)")
    p.add_argument("--demand-seeds", type=int, default=3, help="sementes da baseline para a demanda e o CVw")
    p.add_argument("--conv-seeds", type=int, default=3)
    p.add_argument("--conv-iterations", type=int, default=30, help="lastIteration do estudo de convergência")
    p.add_argument("--innovation-module", default="replanning",
                   help="módulo do config onde fica fractionOfIterationsToDisableInnovation (o do seu config.xml: replanning)")
    p.add_argument("--innovation-frac", type=float, default=0.8)
    p.add_argument("--timing-workers", type=int, nargs="*", default=None)
    p.add_argument("--delta", type=float, default=0.05, help="tolerância relativa do score (EvalConfig.score_tol)")
    p.add_argument("--kappa", type=float, default=0.95, help="cobertura mínima (EvalConfig.coverage_min)")
    p.add_argument("--search-R", type=int, default=1, help="sementes por candidato na busca")
    p.add_argument("--search-ref-seeds", type=int, default=3, help="sementes que definem a referência da baseline")
    p.add_argument("--conf", type=float, default=0.95)
    p.add_argument("--eps", type=float, default=0.05, help="erro relativo alvo de Z1 (para N)")
    p.add_argument("--min-boardings", type=float, default=1.0, help="gene é 'sem efeito' se embarques médios < isto")
    p.add_argument("--budget-h", type=float, default=168.0, help="orçamento de relógio para o plano realista (G3); decisão sua")
    p.add_argument("--mock", action="store_true", help="simulador sintético (sem Java)")
    p.add_argument("--mock-nondeterministic", action="store_true")
    a = p.parse_args(argv)
    if not a.mock and not a.classpath and a.stage in ("demand", "determinism", "noise", "convergence", "timing", "all"):
        p.error("informe --classpath (ou --mock para ensaiar sem Java)")
    return a


def main(argv=None):
    args = parse(argv)
    ctx = Ctx(args)
    jwrite(ctx.p1 / "p1_args.json", {k: v for k, v in vars(args).items()})
    order = {"all": ["scenario", "demand", "determinism", "noise", "convergence"] + (["timing"] if args.timing_workers else []) + ["report"]}
    for st in order.get(args.stage, [args.stage]):
        print(f"\n=== {st} ===")
        globals()[f"stage_{st}"](ctx)
    return ctx


if __name__ == "__main__":
    main()
