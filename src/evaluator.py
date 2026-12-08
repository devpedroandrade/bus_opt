"""Avaliador MATSim: do indivíduo (y, n) a F = (Z1, Z2) e às restrições g_i <= 0.

CAMADAS
-------
1. ESTÁTICA (exata, sem simulador): ``phenotype_key``, ``write_config``, Z2 (``fleet_km``),
   nº de linhas ativas e headways (``headways`` / ``Evaluator.static``).
2. SIMULAÇÃO: ``Evaluator.simulate`` decodifica o indivíduo, escreve o config, roda o MATSim
   (``JavaRunner``) e lê ``fitness.json`` (``read_fitness``) e ``scorestats.csv``.
3. AGREGAÇÃO: ``Evaluator.evaluate`` devolve um ``EvalResult``: F, g_i (viável quando <= 0),
   CV = soma dos excessos e metadados. NSGA-II e MOEA/D só precisam deste objeto.

QUEM MEDE O QUÊ
---------------
* Z2, nº de linhas e headway: do FENÓTIPO (exatos); o Python NÃO usa os valores do Java.
* Z1 (espera média, min), nº de usuários de PT e nº de agentes: depende de ``metrics_source``:
    - ``"events"`` (PADRÃO, não exige mexer no Java): o Python lê os eventos da última iteração
      (``waitingForPt`` -> ``PersonEntersVehicle``) e conta os agentes no arquivo de plans;
    - ``"fitness_json"``: lê o ``fitness.json`` schema 2 (exige o Java corrigido).
* Score médio: do ``scorestats.csv`` (coluna ``avg_executed``, última linha) nos dois modos.
* O ``fitness.json``, se existir, só serve de conferência do Z2 (``z2_gap_km``) no modo events.
* Baseline do score e da cobertura: medidas AQUI, rodando ``decode(encode(real))``
  (``Evaluator.calibrate``). O ``baseline_score`` do Java é ignorado.

CLASSE JAVA USADA
-----------------
``org.matsim.project.MatsimModelImplementation`` (``EvalConfig.main_class``). É a única que adiciona o
módulo STM, registra o ``STMStrategy`` (o config o referencia: sem ele o MATSim aborta) e liga o
``OptimizationMetricsWriter`` que grava o fitness.json. ``RunMatsimWithoutApplication`` e
``RunMatsimFromExamplesUtils`` não fazem nada disso (e a 2ª carrega um cenário de exemplo).

CONTRATO DO fitness.json (schema 2)
-----------------------------------
    {"schema": 2,
     "objectives":  {"avg_wait_time": <min>, "vehicle_distance": <km>},
     "constraints": {"avg_score": ..., "coverage": ..., "max_load_ratio": ...,
                     "active_routes": ..., "max_headway": ...},
     "counts":      {"n_agents": ..., "pt_users": ..., "n_boardings": ...}}
Sem ``schema`` >= 2 o avaliador RECUSA o arquivo (a espera do schema 1 era um proxy, não
uma medida), a não ser com ``EvalConfig.allow_legacy=True`` (só para testar o encanamento).

USO
---
    base = Baseline("scenario/schedule.xml", "scenario/vehicles.xml")
    lengths = load_link_lengths("scenario/link_lengths.csv")
    cfg = EvalConfig(classpath=[".../matsim.jar", ".../seu-projeto.jar"], last_iteration=10,
                     baseline_seeds=(1, 2, 3), extra_params={"STM.stmInfoDir": "/abs/stm_info"})
    ev = Evaluator(base, lengths, "scenario/config.xml", "scenario/network.xml.gz",
                   "scenario/plans.xml", runs_dir="runs", cfg=cfg)
    ev.calibrate()                         # simula a baseline regularizada (cacheada em disco)
    r = ev.evaluate(y, n)                  # r.f = (Z1, Z2); r.g, r.cv, r.feasible
    rs = ev.evaluate_many(pop, workers=4)  # população; fenótipos repetidos simulam uma vez
    ev.n_min                               # limite inferior de n por gene (para o reparo)

CONVENÇÕES
----------
* g_i <= 0  => restrição i satisfeita; g_i é normalizada (adimensional).
* CV = sum(max(0, g_i)); ``feasible`` = CV == 0.
* Indivíduo que viola restrição ESTÁTICA não é simulado (``status="static_infeasible"``);
  ruim de mais para valer a simulação, e a seleção só olha o CV dele.
* Falha do MATSim (código != 0, timeout, sem fitness.json) -> ``status="failed"``, CV alto,
  sem derrubar o GA. Erros SISTEMÁTICOS (java ausente, JSON inválido, schema antigo, STM sem
  dados, falhas demais seguidas) levantam ``EvaluationError``: melhor parar do que otimizar lixo.
"""
import collections
import csv
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from lxml import etree

from decoder import decode, plan, route_band_headway
from individual import Individual, _split_yn
from individual import phenotype_key          # noqa: F401  (reexportada de propósito)

PARSER = etree.XMLParser(load_dtd=False, no_network=True, huge_tree=True)
CFG_DOCTYPE = '<!DOCTYPE config SYSTEM "http://www.matsim.org/files/dtd/config_v2.dtd">'


# =====================================================================================
# Camada 1: config por indivíduo e Z2 (exatos, sem simular)
# =====================================================================================
def write_config(template, run_dir, network, plans, seed=4711, last_iteration=None, threads=None,
                 overwrite_files=None, extra=None, out=None):
    """Cria ``run_dir/config.xml`` copiando o config do usuário e trocando só o necessário.

    Troca (com caminhos ABSOLUTOS, para o MATSim rodar de qualquer pasta):
      transit.transitScheduleFile / vehiclesFile -> arquivos decodificados do indivíduo
      controller.outputDirectory                 -> run_dir/output
      network.inputNetworkFile, plans.inputPlansFile
      global.randomSeed (e opcionalmente lastIteration, numberOfThreads)
    Os OUTROS parâmetros terminados em ``File`` ou ``Dir`` com caminho relativo (ex.:
    ``inputPersonAttributesFile``, ``stmInfoDir``) são convertidos em absolutos, resolvidos a
    partir da pasta do template (é assim que o MATSim os lê). Sem isso quebrariam, porque o
    config gerado mora em ``run_dir``. Tudo o mais (scoring, STMStrategy, módulo STM...) é
    preservado como está.

    ``extra`` (opcional): ``{(módulo, parâmetro): valor}`` aplicado POR ÚLTIMO; cria o módulo e
    o parâmetro se não existirem no template (útil para ``("STM", "stmInfoDir")`` quando o
    template usa o padrão do código Java).

    ``out`` (opcional): onde gravar o config (padrão ``run_dir/config.xml``).

    ``overwrite_files`` (opcional): valor de ``controller.overwriteFiles``
    (``failIfDirectoryExists`` | ``overwriteExistingFiles`` | ``deleteDirectoryIfExists``).
    O seu ``prepareConfig`` em Java já força ``deleteDirectoryIfExists``, então aqui é redundante.

    Levanta KeyError se algum parâmetro esperado não existir no config.
    """
    run_dir = Path(run_dir).resolve()
    tdir = Path(template).resolve().parent
    tree = etree.parse(str(template), PARSER)
    want = {
        ("transit", "transitScheduleFile"): str(run_dir / "transitSchedule.xml"),
        ("transit", "vehiclesFile"): str(run_dir / "transitVehicles.xml"),
        ("network", "inputNetworkFile"): str(Path(network).resolve()),
        ("plans", "inputPlansFile"): str(Path(plans).resolve()),
        ("controller", "outputDirectory"): str(run_dir / "output"),
        ("global", "randomSeed"): str(seed),
    }
    if last_iteration is not None:
        want[("controller", "lastIteration")] = str(last_iteration)
    if threads is not None:
        want[("global", "numberOfThreads")] = str(threads)
    for (mod, name), val in want.items():
        p = tree.find(f"./module[@name='{mod}']/param[@name='{name}']")
        if p is None:
            raise KeyError(f"{mod}.{name} não existe no config")
        p.set("value", val)

    # demais arquivos/pastas do template: relativo ao config ORIGINAL -> absoluto
    for p in tree.iter("param"):
        name, val = p.get("name", ""), p.get("value")
        mod = (p.xpath("ancestor::module[1]/@name") or [""])[0]
        if (mod, name) in want or not name.endswith(("File", "Dir")) or not val:
            continue
        if val.strip().lower() in ("null", "none") or "://" in val or Path(val).is_absolute():
            continue
        p.set("value", str((tdir / val).resolve()))

    for (mod, name), val in (extra or {}).items():
        m = tree.find(f"./module[@name='{mod}']")
        if m is None:
            m = etree.SubElement(tree.getroot(), "module", name=mod)
        p = m.find(f"param[@name='{name}']")
        if p is None:
            p = etree.SubElement(m, "param", name=name)
        p.set("value", str(val))

    if overwrite_files is not None:
        ctrl = tree.find("./module[@name='controller']")
        p = ctrl.find("param[@name='overwriteFiles']")
        if p is None:
            p = etree.SubElement(ctrl, "param", name="overwriteFiles")
        p.set("value", overwrite_files)

    out = Path(out) if out is not None else run_dir / "config.xml"
    tree.write(str(out), pretty_print=True, xml_declaration=True, encoding="UTF-8", doctype=CFG_DOCTYPE)
    return out


def load_link_lengths(csv_path):
    """Lê o CSV gerado por ``tools/extract_link_lengths.py`` -> {link_id: metros}."""
    with open(csv_path) as f:
        return {r["link_id"]: float(r["length_m"]) for r in csv.DictReader(f)}


def route_lengths_m(base, lengths, routes=None):
    """``{route_index: comprimento do traçado em metros}`` para cada ``<transitRoute>``.

    ``routes``: iterável de índices de rota; None = todas as ``R`` rotas do schedule.
    Calcule uma vez (``route_m = route_lengths_m(base, lengths)``) e passe a ``fleet_km``
    para não refazer a soma a cada indivíduo. Levanta KeyError se faltar algum link no CSV.
    """
    indices = range(base.R) if routes is None else routes
    out, missing = {}, set()
    for r in indices:
        links = base.routes[r].links
        miss = [k for k in links if k not in lengths]
        if miss:
            missing.update(miss)
        else:
            out[r] = sum(lengths[k] for k in links)
    if missing:
        raise KeyError(f"{len(missing)} link(s) do traçado sem comprimento no CSV "
                       f"(ex.: {sorted(missing)[:5]})")
    return out


def fleet_km(base, deps, lengths, route_m=None):
    """Z2 = distância total da frota (km), CALCULADA, sem simular.

    Soma, para cada partida decodificada (saída de ``decoder.plan``), o comprimento
    do traçado (soma dos links) da respectiva rota ``r``. Como é função exata do
    fenótipo, NÃO deve ser aprendida pelo substituto neural.

    ``route_m``: resultado de ``route_lengths_m`` (opcional; sem ele, só as rotas que
    aparecem em ``deps`` são somadas, então rotas desativadas não precisam ter links no CSV).
    """
    if route_m is None:
        route_m = route_lengths_m(base, lengths, {x["r"] for x in deps})
    return sum(route_m[x["r"]] for x in deps) / 1000.0


def headways(base, deps):
    """``{(r, h): headway em segundos}`` das partidas decodificadas por ``(rota, faixa)``.

    Para cada ``(r, h)`` é o maior intervalo entre partidas consecutivas; com uma só partida na
    faixa não há intervalo e usa-se a janela de serviço ``base.window[(r, h)][1]``.
    """
    by = collections.defaultdict(list)
    for d in deps:
        by[(d["r"], d["h"])].append(d["dep"])
    out = {}
    for (r, h), ts in by.items():
        ts.sort()
        out[(r, h)] = max(b - a for a, b in zip(ts, ts[1:])) if len(ts) > 1 else base.window[(r, h)][1]
    return out


def itinerary_headways(base, deps):
    """``{(itinerary_idx, h): headway real de corredor em segundos}`` agregando partidas por
    itinerário físico (``base.route_itinerary``) e faixa horária.

    Quando cada ``<transitRoute>`` já é um itinerário único (``base.K == base.R``), coincide com
    ``headways()``. Quando várias ``<transitRoute>`` de viagem única compartilham o mesmo corredor
    (ex.: 1463 rotas em 13 itinerários físicos), mede o maior intervalo real sentido pelo passageiro.
    """
    by = collections.defaultdict(list)
    for d in deps:
        by[(int(base.route_itinerary[d["r"]]), d["h"])].append(d["dep"])
    out = {}
    for (k, h), ts in by.items():
        ts.sort()
        out[(k, h)] = max(b - a for a, b in zip(ts, ts[1:])) if len(ts) > 1 else base.itinerary_window[(k, h)][1]
    return out


# =====================================================================================
# Configuração do avaliador
# =====================================================================================
@dataclass
class EvalConfig:
    """Parâmetros do avaliador em nível de rotas (``<transitRoute>``)."""
    # ---- restrições
    r_min: Optional[int] = None          # None -> ceil(0.5 * R)
    r_max: Optional[int] = None          # None -> R (coluna 0 é binária)
    max_fleet: Optional[int] = None      # teto global opcional de frota ativa simultânea por faixa
    headway_max_s: Optional[float] = None    # escalar fixo; None -> regra relativa abaixo
    headway_factor: float = 2.0          # limite por (r, h) = max(hw_base, min(fator*hw_base, cap))
    headway_cap_s: float = 3600.0        # ... e a baseline sempre cabe
    score_tol: float = 0.05              # AvgScore >= base - tol*|base|  (vale com base negativa)
    coverage_min: float = 0.95           # usuários de PT atendidos / os da baseline
    load_max: float = 1.0                # carga/capacidade (inerte: o QSim já limita o embarque)
    # ---- simulação
    seed: int = 4711
    baseline_seeds: tuple = (4711,)      # use 3-5 para a baseline ser menos ruidosa
    last_iteration: Optional[int] = None     # None -> o do template (10)
    threads: Optional[int] = None            # global.numberOfThreads; None -> o do template (4)
    timeout_s: float = 3 * 3600
    java: str = "java"
    jvm_args: tuple = ("-Xmx8g", "-Duser.language=en", "-Duser.country=US")
    classpath: object = ""               # str ou lista: MATSim + seu projeto compilado
    main_class: str = "org.matsim.project.MatsimModelImplementation"
    extra_params: dict = field(default_factory=dict)   # {"STM.stmInfoDir": "/abs/stm_info"}
    require_stm_info: bool = True        # falha se o log disser n_routes=0 / loading=0
    metrics_source: str = "events"       # "events" (Z1/cobertura pelos eventos) | "fitness_json" (schema 2)
    unserved_wait_penalty_s: Optional[float] = None  # penalidade (s) para esperas sem embarque em Z1 (None = ignora)
    config_beside_template: bool = False  # grava config dentro de run_dir (evita vazamento de .eval_*.xml em scenario/)
    # ---- comportamento
    skip_sim_if_static_infeasible: bool = True
    z1_penalty_factor: float = 3.0       # Z1 de quem não foi medido = fator * Z1 da baseline
    failure_cv: float = 1.0              # g_score = g_coverage = failure_cv quando o MATSim falha
    max_consecutive_failures: int = 5
    cleanup: bool = True                 # apaga ITERS/ e output_*.xml.gz depois de ler
    allow_legacy: bool = False           # aceita fitness.json schema 1 (Z1 proxy!)


G_KEYS = ("R_min", "R_max", "headway", "score", "coverage", "load")


class EvaluationError(RuntimeError):
    """Erro SISTEMÁTICO: repetir não adianta; o avaliador para em vez de gerar resultados lixo."""


class MatsimFailed(RuntimeError):
    """Falha DESTE indivíduo (código != 0, timeout, sem fitness.json): vira status='failed'."""


def headway_limits(hw0, cfg):
    """{(l, h): limite de headway (s)}. Escalar fixo se ``headway_max_s``; senão relativo à baseline."""
    if cfg.headway_max_s is not None:
        return {k: float(cfg.headway_max_s) for k in hw0}
    return {k: max(v, min(cfg.headway_factor * v, cfg.headway_cap_s)) for k, v in hw0.items()}


# =====================================================================================
# Camada 2: rodar o MATSim e ler as saídas
# =====================================================================================
def build_command(cfg, config_path):
    cp = cfg.classpath if isinstance(cfg.classpath, str) else os.pathsep.join(map(str, cfg.classpath))
    if not cp:
        raise EvaluationError("EvalConfig.classpath vazio: informe o classpath do MATSim + projeto")
    return [cfg.java, *cfg.jvm_args, "-cp", cp, cfg.main_class, "run", "--config", str(config_path)]


class JavaRunner:
    """Roda ``java -cp ... MatsimModelImplementation --config <run_dir>/config.xml``."""

    def __init__(self, cfg):
        self.cfg = cfg

    def __call__(self, config_path, run_dir):
        cmd = build_command(self.cfg, config_path)
        log = Path(run_dir) / "matsim.log"
        with open(log, "wb") as fh:
            try:
                p = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=str(run_dir),
                                   timeout=self.cfg.timeout_s)
            except subprocess.TimeoutExpired as e:
                raise MatsimFailed(f"timeout de {self.cfg.timeout_s:.0f}s") from e
            except FileNotFoundError as e:
                raise EvaluationError(f"executável não encontrado: {cmd[0]}") from e
        if p.returncode != 0:
            raise MatsimFailed(f"MATSim terminou com código {p.returncode}; veja {log}")


def read_score_stats(out_dir):
    """Score médio EXECUTADO da última iteração, lido do ``scorestats.csv`` (None se ilegível).

    Detecta o separador (; , ou tab) e a coluna pelo cabeçalho (``avg_executed``); sem cabeçalho
    reconhecível usa a coluna 1. Não depende do índice fixo do Java.
    """
    p = Path(out_dir) / "scorestats.csv"
    if not p.exists():
        return None
    lines = [l for l in p.read_text(errors="replace").splitlines() if l.strip()]
    if len(lines) < 2:
        return None
    delim = max(";\t,", key=lines[0].count)
    cols = [c.strip().lower().replace(".", "").replace(" ", "_") for c in lines[0].split(delim)]
    idx = next((i for i, c in enumerate(cols) if "executed" in c), 1)
    try:
        val = lines[-1].split(delim)[idx].strip()
        return float(val if delim == "," else val.replace(",", "."))
    except (IndexError, ValueError):
        return None


_COMMA_NUM = re.compile(r"(?<![\w.])(-?\d+),(\d{4})(?!\d)")        # só o formato %.4f do Java


def read_fitness(out_dir, cfg):
    """Lê ``out_dir/fitness.json`` -> dict de métricas da SIMULAÇÃO (ver contrato no docstring)."""
    f = Path(out_dir) / "fitness.json"
    if not f.exists():
        raise MatsimFailed(f"{f} não foi gerado (o notifyShutdown do Java falhou?)")
    text = f.read_text()
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as e:
        hint = (f"{f} não é JSON válido ({e}). Se há números como 12,3456, o String.format do Java usou "
                "a vírgula decimal do idioma do sistema: use String.format(Locale.ROOT, ...)")
        if not cfg.allow_legacy:
            raise EvaluationError(hint) from e
        try:                                  # legado: %.4f em pt-BR -> 12,3456
            raw = json.loads(_COMMA_NUM.sub(r"\1.\2", text))
        except json.JSONDecodeError:
            raise EvaluationError(hint) from e
        warnings.warn("fitness.json com vírgula decimal (Locale do sistema): corrigido só por allow_legacy")
    schema = int(raw.get("schema", 1))
    if schema < 2 and not cfg.allow_legacy:
        raise EvaluationError(
            "fitness.json schema 1: a espera é um proxy (maxHeadway/120), a cobertura é sempre 1 e o "
            "baseline_score é fixo. Atualize o Java (schema 2) ou use allow_legacy=True só para testes.")
    obj, con, cnt = raw.get("objectives", {}), raw.get("constraints", {}), raw.get("counts", {})
    try:
        sim = dict(
            schema=schema,
            avg_wait=float(obj["avg_wait_time"]),                # minutos
            vehicle_km_java=float(obj["vehicle_distance"]),
            avg_score_java=float(con["avg_score"]),
            max_load_ratio=float(con.get("max_load_ratio", 0.0)),
            active_routes_java=int(con.get("active_routes", -1)),
            max_headway_java=float(con.get("max_headway", -1.0)),
        )
        if schema >= 2:
            sim.update(n_agents=int(cnt["n_agents"]), pt_users=int(cnt["pt_users"]),
                       n_boardings=int(cnt["n_boardings"]))
        else:
            warnings.warn("fitness.json schema 1: Z1 e cobertura NÃO são medidas (allow_legacy)")
            sim.update(n_agents=1, pt_users=float(con.get("coverage", 1.0)), n_boardings=1, legacy=True)
    except KeyError as e:
        raise EvaluationError(f"{f}: campo ausente {e}") from e
    stats = read_score_stats(out_dir)
    sim["avg_score"] = stats if stats is not None else sim["avg_score_java"]
    sim["score_source"] = "scorestats.csv" if stats is not None else "fitness.json"
    return sim


_STM_RE = re.compile(r"\[STM_INFO\] seed: n_routes=(\d+) paradas, loading=(\d+) paradas")


def check_stm_log(log_path):
    """O StmDataProvider ENGOLE erros de leitura (só imprime) e segue com dados vazios, o que
    muda o comportamento do STMStrategy sem ninguém perceber. Aqui isso vira erro."""
    p = Path(log_path)
    if not p.exists():
        return
    with open(p, "rb") as fh:
        text = fh.read(2_000_000).decode("utf-8", "replace")
    m = _STM_RE.search(text)
    if m and (int(m.group(1)) == 0 or int(m.group(2)) == 0):
        raise EvaluationError(
            f"StmDataProvider carregou n_routes={m.group(1)}, loading={m.group(2)} ({p}). "
            "Provável stmInfoDir relativo resolvido a partir de run_dir: passe-o em "
            "EvalConfig.extra_params={'STM.stmInfoDir': '/caminho/absoluto'}.")


def _free(el):
    """Libera ``el`` e os irmãos anteriores (memória constante em arquivos grandes)."""
    el.clear()
    parent = el.getparent()
    if parent is not None:
        while el.getprevious() is not None:
            del parent[0]


def _open(path):
    s = str(path)
    if s.endswith(".gz"):
        return gzip.open(path, "rb")
    if s.endswith(".zst"):
        from compression import zstd
        return zstd.open(path, "rb")
    return open(path, "rb")


def count_agents(plans_path):
    """Nº de ``<person>`` no arquivo de plans (.xml ou .xml.gz), em streaming."""
    n = 0
    with _open(plans_path) as f:
        for _, el in etree.iterparse(f, events=("end",), tag="person", load_dtd=False,
                                     no_network=True, huge_tree=True):
            n += 1
            _free(el)
    return n


def find_events(out_dir):
    out = Path(out_dir)
    for name in ("output_events.xml.zst", "output_events.xml.gz", "output_events.xml"):
        if (out / name).exists():
            return out / name
    its = sorted(out.glob("ITERS/it.*/*.events.xml*"), key=lambda p: int(p.parent.name.split(".")[1]))
    if its:
        return its[-1]
    raise EvaluationError(f"nenhum arquivo de eventos em {out}: confira controller.eventsFileFormat=xml "
                          "e controller.writeEventsInterval no config")


def events_metrics(out_dir):
    """Espera, embarques e esperas sem embarque (``unserved``) medidos nos EVENTOS (última iteração).

    Espera de um embarque = ``PersonEntersVehicle`` - ``waitingForPt`` da mesma pessoa. Motoristas
    não têm ``waitingForPt`` (ignorados). Se um mesmo agente emitir novo ``waitingForPt`` sem ter
    embarcado no anterior, o anterior é contabilizado em ``unserved`` (não é sobrescrito em silêncio).
    Devolve ``{wait_s, boardings, pt_users, unserved, file}``.
    """
    path = find_events(out_dir)
    waiting, users, total, boardings, abandoned, seen = {}, set(), 0.0, 0, 0, 0
    with _open(path) as f:
        for _, el in etree.iterparse(f, events=("end",), tag="event", load_dtd=False,
                                     no_network=True, huge_tree=True):
            seen += 1
            kind = el.get("type")
            if kind == "waitingForPt":
                who = el.get("agent") or el.get("person")
                if who in waiting:
                    abandoned += 1
                waiting[who] = float(el.get("time"))
            elif kind in ("PersonEntersVehicle", "PersonEntersPtVehicle"):
                who = el.get("person")
                t0 = waiting.pop(who, None)
                if t0 is not None:
                    total += float(el.get("time")) - t0
                    boardings += 1
                    users.add(who)
            _free(el)
    if seen == 0:
        raise EvaluationError(f"{path} não tem <event> (formato de eventos não é XML?)")
    return dict(wait_s=total, boardings=boardings, pt_users=len(users),
                unserved=abandoned + len(waiting), file=path)


def _optional_fitness(out_dir):
    f = Path(out_dir) / "fitness.json"
    if not f.exists():
        return {}
    try:
        text = f.read_text()
        try:
            raw = json.loads(text)
        except json.JSONDecodeError:
            raw = json.loads(_COMMA_NUM.sub(r"\1.\2", text))
        obj, con = raw.get("objectives", {}), raw.get("constraints", {})
        return dict(
            vehicle_km=float(obj["vehicle_distance"]),
            avg_score=float(con["avg_score"]),
            baseline_score=float(con.get("baseline_score", 0.0)),
            coverage=float(con.get("coverage", 1.0)),
            max_load_ratio=float(con.get("max_load_ratio", 0.0)),
            active_routes=int(con.get("active_routes", -1)),
            max_headway=float(con.get("max_headway", -1.0)),
        )
    except (KeyError, TypeError, ValueError):
        return {}


def read_sim_metrics(out_dir, n_agents, unserved_wait_penalty_s=None):
    em = events_metrics(out_dir)
    score = read_score_stats(out_dir)
    if score is None:
        raise EvaluationError(f"{out_dir}/scorestats.csv ausente ou ilegível")
    opt = _optional_fitness(out_dir)
    eff_wait_s = em["wait_s"]
    eff_n = em["boardings"]
    if unserved_wait_penalty_s is not None and em["unserved"] > 0:
        eff_wait_s += float(unserved_wait_penalty_s) * em["unserved"]
        eff_n += em["unserved"]
    return dict(
        schema="events",
        avg_wait=(eff_wait_s / eff_n / 60.0) if eff_n else 0.0,
        vehicle_km_java=opt.get("vehicle_km"),
        avg_score_java=opt.get("avg_score"),
        baseline_score_java=opt.get("baseline_score"),
        coverage_java=opt.get("coverage"),
        max_load_ratio=opt.get("max_load_ratio", 0.0),
        active_routes_java=opt.get("active_routes", -1),
        max_headway_java=opt.get("max_headway", -1.0),
        n_agents=int(n_agents),
        pt_users=em["pt_users"],
        n_boardings=em["boardings"],
        unserved=em["unserved"],
        avg_score=score,
        score_source="scorestats.csv",
        events_file=Path(em["file"]).name,
    )


def _cleanup(out_dir):
    out = Path(out_dir)
    shutil.rmtree(out / "ITERS", ignore_errors=True)
    for pat in ("output_*.xml.gz", "output_*.xml.zst"):
        for f in out.glob(pat):
            f.unlink(missing_ok=True)

# =====================================================================================
# Camada 3: avaliação completa
# =====================================================================================
@dataclass
class EvalResult:
    key: str
    status: str                  # ok | cached | static_infeasible | failed
    seed: int
    f: tuple                     # (Z1 espera média [min], Z2 distância da frota [km])
    g: dict                      # g_i <= 0 satisfeita (chaves G_KEYS)
    cv: float
    feasible: bool
    measured: bool               # Z1 veio do MATSim (False: Z1 é penalidade; não treine nele)
    metrics: dict = field(default_factory=dict)
    runtime_s: float = 0.0
    error: Optional[str] = None

    def g_vector(self):
        return [self.g[k] for k in G_KEYS]

    def to_dict(self):
        return asdict(self)


class Evaluator:
    """Avalia indivíduos (y, n) neste cenário. Chame ``calibrate()`` uma vez antes de ``evaluate``.

    ``runner(config_path, run_dir)``: injetável (testes usam um falso; o padrão é ``JavaRunner``).
    ``lengths``: {link_id: metros} (``load_link_lengths``). Cache em disco: ``runs_dir/<chave>/``;
    um indivíduo está "pronto" quando existe ``result.json`` (escrito por último, atomicamente).
    """

    def __init__(self, base, lengths, template, network, plans, runs_dir="runs", cfg=None, runner=None):
        self.base, self.lengths = base, lengths
        self.cfg = cfg or EvalConfig()
        self.template, self.network, self.plans = Path(template), Path(network), Path(plans)
        self.runs_dir = Path(runs_dir)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.runner = runner or JavaRunner(self.cfg)
        self.route_m = route_lengths_m(base, lengths)
        self.M0 = base.encode_baseline_matrix()
        self.y0, self.n0 = self.M0[:, 0].copy(), self.M0[:, 1:].copy()
        base_deps = plan(base, self.y0, self.n0)[0]
        self.hw0 = headways(base, base_deps)
        self.hw_lim = headway_limits(self.hw0, self.cfg)
        self.itin_hw0 = itinerary_headways(base, base_deps)
        self.itin_hw_lim = headway_limits(self.itin_hw0, self.cfg)
        self.r_min = self.cfg.r_min if self.cfg.r_min is not None else math.ceil(0.5 * base.R)
        self.r_max = self.cfg.r_max if self.cfg.r_max is not None else base.R
        if self.cfg.metrics_source not in ("events", "fitness_json"):
            raise ValueError("metrics_source deve ser 'events' ou 'fitness_json'")
        self.n_agents = count_agents(self.plans) if self.cfg.metrics_source == "events" else None
        self.n_min = self._headway_n_min()
        self.tag = f"{base.fingerprint}-{self._sim_fingerprint()}"
        self.ref = None
        self._glock = threading.Lock()
        self._locks = {}
        self._fails = 0

    # ------------------------------------------------------------------ utilidades
    def _sim_fingerprint(self):
        """Tudo que muda o resultado do MATSim e não está no fenótipo: config, rede, plans, iterações."""
        h = hashlib.md5()
        for p in (self.template, self.network, self.plans):
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
        h.update(repr((self.cfg.last_iteration, sorted(self.cfg.extra_params.items()))).encode())
        return h.hexdigest()[:12]

    def _headway_n_min(self):
        """Matriz ``(R, H)``: menor ``n`` (``B_min``) de cada ``(rota, faixa)`` que respeita o headway
        máximo (0 onde não há serviço na baseline).

        O headway de ``(r, h)`` depende exclusivamente de ``n[r, h]`` via ``route_band_headway``,
        então o cálculo é O(R * H * n_max) e instantâneo mesmo para milhares de rotas.
        """
        base = self.base
        nm = np.zeros((base.R, base.H), dtype=int)
        b_min = max(1, int(base.cfg.b_min))
        for r in range(base.R):
            n_hi = int(base.n_max[r])
            for h in range(base.H):
                if not base.mask[r, h]:
                    continue
                lim = self.hw_lim[(r, h)]
                for k in range(b_min, n_hi + 1):
                    if route_band_headway(base, r, h, k) <= lim + 1e-6:
                        nm[r, h] = k
                        break
                else:
                    raise EvaluationError(
                        f"headway máximo de {lim:.0f}s é inatingível na rota {base.routes[r].route_id}, "
                        f"faixa {h}, mesmo com n_max={n_hi}: aumente headway_max_s/headway_factor")
        return nm

    def key(self, y, n=None, seed=None):
        y_arr, n_arr = _split_yn(y, n)
        seed = self.cfg.seed if seed is None else seed
        return phenotype_key(y_arr, n_arr, seed, mask=self.base.mask, tag=self.tag)

    def _lock_for(self, key):
        with self._glock:
            return self._locks.setdefault(key, threading.Lock())

    @staticmethod
    def _atomic_json(path, obj):
        tmp = Path(str(path) + ".tmp")
        tmp.write_text(json.dumps(obj))
        os.replace(tmp, path)

    def _last_iteration(self):
        if self.cfg.last_iteration is not None:
            return int(self.cfg.last_iteration)
        p = etree.parse(str(self.template), PARSER).find("./module[@name='controller']/param[@name='lastIteration']")
        return int(p.get("value"))

    def _extra(self):
        out = {}
        if self.cfg.metrics_source == "events":          # garante eventos gravados na ÚLTIMA iteração
            out[("controller", "writeEventsInterval")] = str(max(1, self._last_iteration()))
        # Resolve STM.stmInfoDir automaticamente para <pasta_do_template>/STM_INFO se existir e não estiver no template
        stm_default = self.template.resolve().parent / "STM_INFO"
        if stm_default.is_dir():
            tpl = etree.parse(str(self.template), PARSER)
            if tpl.find("./module[@name='STM']/param[@name='stmInfoDir']") is None:
                out[("STM", "stmInfoDir")] = str(stm_default)
        for k, v in self.cfg.extra_params.items():
            mod, name = k.split(".", 1)
            out[(mod, name)] = v
        return out

    # ------------------------------------------------------------------ camada estática
    def static(self, y, n=None):
        """Métricas exatas do fenótipo em nível de rotas: Z2, nº de rotas/linhas ativas,
        frota efetiva por faixa, headways e ciclos inviáveis."""
        y_raw, n_raw = _split_yn(y, n)
        y_arr = (np.asarray(y_raw) != 0).astype(int)
        n_arr = np.asarray(n_raw, dtype=int)
        n_eff = np.where(self.base.mask, y_arr[:, None] * n_arr, 0)
        deps, warn = plan(self.base, y_arr, n_arr)
        hw = headways(self.base, deps)
        itin_hw = itinerary_headways(self.base, deps)
        lines_active = sum(1 for rs in self.base.line_routes.values() if any(y_arr[r] for r in rs))
        fleet_by_band = [int(n_eff[:, h].sum()) for h in range(self.base.H)]
        return dict(
            z2_km=fleet_km(self.base, deps, self.lengths, self.route_m),
            r_active=int(np.count_nonzero(y_arr)),
            lines_active=int(lines_active),
            fleet_by_band=fleet_by_band,
            fleet_max=max(fleet_by_band) if fleet_by_band else 0,
            headway_s=hw,
            itin_headway_s=itin_hw,
            headway_max_s=max(itin_hw.values()) if itin_hw else 0.0,
            n_departures=len(deps),
            infeasible_cycles=len(warn),
        )

    def static_constraints(self, st):
        R = self.base.R
        r_max_g = (st["r_active"] - self.r_max) / R
        if self.cfg.max_fleet is not None:
            cap = max(int(self.cfg.max_fleet), 1)
            fleet_g = (st["fleet_max"] - cap) / cap
            if fleet_g > 0:
                r_max_g = max(r_max_g, fleet_g)
        g = {"R_min": (self.r_min - st["r_active"]) / R, "R_max": r_max_g}
        ex = [(v - self.hw_lim[k]) / self.hw_lim[k] for k, v in st["headway_s"].items()]
        if self.base.K < self.base.R:
            ex.extend(
                (v - self.itin_hw_lim[k]) / self.itin_hw_lim[k]
                for k, v in st.get("itin_headway_s", {}).items()
                if k in self.itin_hw_lim
            )
        g["headway"] = max(ex) if ex else 0.0
        return g

    # ------------------------------------------------------------------ camada de simulação
    def simulate(self, y, n, seed):
        """Roda (ou recupera do cache) o MATSim deste indivíduo. Devolve (sim, rodou_agora)."""
        key = self.key(y, n, seed)
        run_dir = self.runs_dir / key
        with self._lock_for(key):
            done = run_dir / "result.json"
            if done.exists():
                return json.loads(done.read_text())["sim"], False
            if run_dir.exists():                    # sobra de uma execução interrompida/falha
                shutil.rmtree(run_dir)
            run_dir.mkdir(parents=True)
            t0 = time.time()
            decode(self.base, y, n, run_dir)
            beside = (self.template.resolve().parent / f".eval_{key}.xml") if self.cfg.config_beside_template else None
            cfg_path = write_config(self.template, run_dir, self.network, self.plans, seed=seed,
                                    last_iteration=self.cfg.last_iteration, threads=self.cfg.threads,
                                    extra=self._extra(), out=beside)
            try:
                self.runner(cfg_path, run_dir)
            finally:
                if beside is not None and beside.exists():      # guarda uma cópia na pasta da execução
                    shutil.copy(beside, run_dir / "config.xml")
                    beside.unlink()
            if self.cfg.metrics_source == "events":
                sim = read_sim_metrics(run_dir / "output", self.n_agents, self.cfg.unserved_wait_penalty_s)
            else:
                sim = read_fitness(run_dir / "output", self.cfg)
            if self.cfg.require_stm_info:
                check_stm_log(run_dir / "matsim.log")
            sim["runtime_s"] = round(time.time() - t0, 2)
            self._atomic_json(done, {"key": key, "seed": seed, "tag": self.tag, "sim": sim})
            self._log_dataset(key, seed, y, n, sim)
            if self.cfg.cleanup:
                _cleanup(run_dir / "output")
            return sim, True

    def _log_dataset(self, key, seed, y, n, sim):
        """Uma linha por simulação real: o dataset de treino do substituto neural."""
        y = (np.asarray(y) != 0).astype(int)
        n_eff = np.where(self.base.mask, y[:, None] * np.asarray(n), 0)
        line = json.dumps(dict(key=key, seed=seed, y=y.tolist(), n_eff=n_eff.tolist(),
                               z2_km=self.static(y, n)["z2_km"], sim=sim))
        with self._glock:
            with open(self.runs_dir / "dataset.jsonl", "a") as f:
                f.write(line + "\n")

    # ------------------------------------------------------------------ baseline
    def measure_reference(self, seeds=None, workers=1):
        """Mede a baseline REGULARIZADA, ``decode(encode(real))``, nas ``seeds`` e devolve o dict de
        referência (Z1, score, usuários de PT: média sobre as sementes). NÃO altera ``self.ref``.

        Serve para a validação final de fronteiras: a baseline tem de ser medida com as MESMAS
        sementes (e a mesma quantidade delas) dos candidatos, senão compara-se uma média de R
        sementes com uma única observação. Reaproveita o cache em disco."""
        seeds = tuple(seeds or self.cfg.baseline_seeds)
        if workers <= 1 or len(seeds) <= 1:
            sims = [self.simulate(self.y0, self.n0, s)[0] for s in seeds]
        else:
            with ThreadPoolExecutor(min(workers, len(seeds))) as ex:
                futs = [ex.submit(self.simulate, self.y0, self.n0, s) for s in seeds]
                sims = [f.result()[0] for f in futs]
        mean = lambda k: float(np.mean([s[k] for s in sims]))      # noqa: E731
        ref = dict(z1=mean("avg_wait"), score=mean("avg_score"), pt_users=mean("pt_users"),
                   n_agents=mean("n_agents"), z2_km=self.static(self.y0, self.n0)["z2_km"],
                   seeds=list(seeds))
        if ref["pt_users"] <= 0:
            raise EvaluationError("a baseline não tem usuários de PT: a cobertura relativa não faz sentido")
        return ref

    def calibrate(self, seeds=None):
        """Roda a baseline (``measure_reference``) e FIXA a referência do score, da cobertura e do Z1
        (média sobre as sementes) usada por ``evaluate``. Reaproveita o cache em disco."""
        ref = self.measure_reference(seeds)
        self.ref = ref
        self._atomic_json(self.runs_dir / "baseline.json", dict(tag=self.tag, **ref))
        return ref

    def sim_constraints(self, sim, ref=None):
        """g_i dependentes da simulação. ``ref`` (opcional) substitui ``self.ref``: é como a validação
        final compara candidatos e baseline medidos com as mesmas sementes."""
        c = self.cfg
        ref = self.ref if ref is None else ref
        base_s = ref["score"]
        thr = base_s - c.score_tol * abs(base_s)         # com base < 0, 0.95*base exigiria MELHORAR
        cov = sim["pt_users"] / ref["pt_users"]
        return {"score": (thr - sim["avg_score"]) / max(abs(base_s), 1.0),
                "coverage": (c.coverage_min - cov) / c.coverage_min,
                "load": sim["max_load_ratio"] - c.load_max}

    # ------------------------------------------------------------------ avaliação
    def _finish(self, key, status, seed, z1, z2, g, measured, metrics, t0, error=None):
        full = {k: float(g.get(k, 0.0)) for k in G_KEYS}
        cv = sum(max(0.0, v) for v in full.values())
        return EvalResult(key=key, status=status, seed=seed, f=(float(z1), float(z2)), g=full, cv=cv,
                          feasible=cv <= 1e-9, measured=measured, metrics=metrics,
                          runtime_s=round(time.time() - t0, 3), error=error)

    def evaluate(self, y, n=None, seed=None):
        """Avalia UM genótipo ``M`` (R × (1+H)), ``Individual`` ou ``(y, n)`` -> ``EvalResult``.
        Rotas desativadas (``M[i, 0] == 0``) e genes dormentes são tratados pela máscara de ativação."""
        if self.ref is None:
            raise EvaluationError("chame calibrate() antes de evaluate()")
        seed = self.cfg.seed if seed is None else seed
        t0 = time.time()
        y_raw, n_raw = _split_yn(y, n)
        y_arr = np.asarray(y_raw, dtype=int)
        n_arr = np.asarray(n_raw, dtype=int)
        Individual(y_arr, n_arr).validate(
            n_max=self.base.n_max, r_min=0, r_max=self.base.R, n_min=0, mask=self.base.mask
        )
        key = self.key(y_arr, n_arr, seed)
        st = self.static(y_arr, n_arr)
        g = self.static_constraints(st)
        metrics = {k: v for k, v in st.items() if k not in ("headway_s", "itin_headway_s")}
        z1_pen = self.cfg.z1_penalty_factor * self.ref["z1"]
        if self.cfg.skip_sim_if_static_infeasible and any(v > 0 for v in g.values()):
            return self._finish(key, "static_infeasible", seed, z1_pen, st["z2_km"], g, False, metrics, t0)
        try:
            sim, fresh = self.simulate(y_arr, n_arr, seed)
        except MatsimFailed as e:
            with self._glock:
                self._fails += 1
                if self._fails >= self.cfg.max_consecutive_failures:
                    raise EvaluationError(f"{self._fails} falhas seguidas do MATSim; último erro: {e}") from e
            g.update(score=self.cfg.failure_cv, coverage=self.cfg.failure_cv)
            return self._finish(key, "failed", seed, z1_pen, st["z2_km"], g, False, metrics, t0, error=str(e))
        if fresh:
            with self._glock:
                self._fails = 0
        g.update(self.sim_constraints(sim))
        measured = sim["n_boardings"] > 0
        metrics.update({k: sim[k] for k in ("avg_wait", "avg_score", "pt_users", "n_agents", "n_boardings",
                                            "max_load_ratio")})
        if "unserved" in sim:
            metrics["unserved"] = sim["unserved"]
        metrics["coverage"] = sim["pt_users"] / self.ref["pt_users"]
        if sim.get("vehicle_km_java") is not None:                        # conferência: Python - Java =
            metrics["z2_km_java"] = sim["vehicle_km_java"]                # ~ soma do 1º link de cada partida
            metrics["z2_gap_km"] = st["z2_km"] - sim["vehicle_km_java"]
        metrics["score_source"] = sim["score_source"]
        # custo ORIGINAL da simulação (vem do result.json, então vale também num acerto de cache):
        # é a base para comparar custo entre algoritmos sem depender de quem rodou primeiro
        metrics["sim_runtime_s"] = float(sim.get("runtime_s") or 0.0)
        return self._finish(key, "ok" if fresh else "cached", seed, sim["avg_wait"] if measured else z1_pen,
                            st["z2_km"], g, measured, metrics, t0)

    @staticmethod
    def _yn(ind):
        if hasattr(ind, "y") and hasattr(ind, "n"):
            return ind.y, ind.n
        if isinstance(ind, np.ndarray) and ind.ndim == 2:
            return ind[:, 0], ind[:, 1:]
        return ind[0], ind[1]

    def evaluate_many(self, pop, workers=1, seed=None):
        """Avalia uma população (lista de ``Individual``, matrizes ``M`` ou ``(y, n)``). Indivíduos
        com a mesma chave (mesmo fenótipo) são simulados UMA vez; a ordem do resultado é a da entrada."""
        seed = self.cfg.seed if seed is None else seed
        items = [self._yn(p) for p in pop]
        keys = [self.key(np.asarray(y).astype(int), np.asarray(n).astype(int), seed) for y, n in items]
        uniq = {}
        for k, yn in zip(keys, items):
            uniq.setdefault(k, yn)
        if workers <= 1:
            res = {k: self.evaluate(*yn, seed=seed) for k, yn in uniq.items()}
        else:
            res = {}
            ex = ThreadPoolExecutor(workers)
            fut_to_key = {ex.submit(self.evaluate, *yn, seed): k for k, yn in uniq.items()}
            try:
                for fut in as_completed(fut_to_key):
                    res[fut_to_key[fut]] = fut.result()
            except Exception:
                for f in fut_to_key:
                    f.cancel()
                ex.shutdown(wait=False, cancel_futures=True)
                raise
            else:
                ex.shutdown(wait=True)
        return [res[k] for k in keys]

    def evaluate_vector(self, v, seed=None):
        """Para o pymoo: vetor plano (``Individual.to_vector``) -> (F, G) com G no formato g <= 0."""
        ind = Individual.from_vector(v, self.base.R, self.base.H)
        r = self.evaluate(ind.y, ind.n, seed)
        return list(r.f), r.g_vector()
