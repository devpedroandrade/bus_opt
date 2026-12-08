"""Codificador/decodificador em nível de ROTAS (``<transitRoute>``):
cromossomo matricial ``M`` (R × (1 + H))  <->  ``transitSchedule.xml`` + ``transitVehicles.xml``.

GRANULARIDADE POR ``<transitRoute>``
------------------------------------
Cada linha ``i in {0, ..., R-1}`` da matriz do cromossomo ``M`` corresponde a um
elemento ``<transitRoute>`` extraído do ``schedule.xml`` (ordenado de forma
determinística por ``(transitLine/@id, transitRoute/@id)``).

No ``schedule.xml`` real do projeto (horário realizado por bloco de veículo), há
múltiplos ``<transitRoute>`` que compartilham o mesmo itinerário físico
(mesma descrição/paradas/links em horários distintos, cada um com sua partida).
Mantém-se a granularidade EXATA por elemento ``<transitRoute>`` do arquivo
(sem deduplicar por itinerário físico), expondo ``Baseline.physical_itineraries``
para agregações e relatórios.

SEMÂNTICA DA MATRIZ ``M`` (R × (1 + H))
---------------------------------------
* ``M[i, 0] in {0, 1}``: ativa (``1``) ou desativa (``0``) a rota ``i``.
  Quando ``M[i, 0] == 0``, a frota efetiva da rota ``i`` é ``0`` em todas as
  faixas horárias (máscara de ativação) e o ``<transitRoute>`` é omitido do XML.
  Se TODAS as rotas de um ``<transitLine>`` forem desativadas, o elemento pai
  ``<transitLine>`` também é removido (integridade do ``transitSchedule_v2.dtd``).
* ``M[i, 1 + h] in Z_{>=0}``: quantidade de ônibus/viagens alocadas para a rota
  ``i`` na faixa horária ``h`` (onde ``Baseline.mask[i, h]`` é True).
  A frequência gerada na faixa é proporcional a ``M[i, 1 + h]``:
      ``nº de partidas = max(1, round(c0[i, h] * M[i, 1 + h] / n_base[i, h]))``
      ``intervalo (hw) = W / nº de partidas``
  preservando integralmente ``arrivalOffset`` e ``departureOffset`` do
  ``<routeProfile>`` original e atribuindo ``vehicleRefId`` válidos.
"""
import collections
import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from lxml import etree

from individual import Individual, _split_yn, phenotype_key

# Parser seguro: não baixa DTD da internet e aguenta arquivos grandes (6 MB+).
PARSER = etree.XMLParser(load_dtd=False, no_network=True, huge_tree=True)
DOCTYPE = '<!DOCTYPE transitSchedule SYSTEM "http://www.matsim.org/files/dtd/transitSchedule_v2.dtd">'
VEH_NS = "http://www.matsim.org/files/dtd"          # namespace do arquivo de veículos


def to_s(hms):
    """'05:28:28' -> 19708 (segundos desde 00:00; aceita horas >= 24)."""
    h, m, s = hms.split(":")
    return int(h) * 3600 + int(m) * 60 + int(s)


def to_hms(sec):
    """19708 -> '05:28:28' (inverso de ``to_s``)."""
    sec = int(round(sec))
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def stop_offsets(stop):
    """(chegada_s, partida_s) de um elemento ``<stop>`` do ``routeProfile``.

    O MATSim costuma omitir ``arrivalOffset`` na 1ª parada e ``departureOffset`` na
    última; o atributo ausente copia o outro. Sem nenhum dos dois, o schedule é inválido.
    """
    a, d = stop.get("arrivalOffset"), stop.get("departureOffset")
    if a is None and d is None:
        raise ValueError(f"parada {stop.get('refId')} sem arrivalOffset nem departureOffset")
    a = a if a is not None else d
    d = d if d is not None else a
    a_s, d_s = to_s(a), to_s(d)
    return a_s, max(a_s, d_s)


@dataclass
class RouteMeta:
    """Metadados completos de um elemento ``<transitRoute>`` extraído do ``schedule.xml``."""
    index: int
    line_id: str
    line_name: Optional[str]
    route_id: str
    description: str
    transport_mode: str
    route_profile: list          # [(refId, arrival_s, departure_s, awaitDeparture), ...]
    links: list                  # [link_ref_id, ...]
    original_departures: list    # [{"id", "departureTime", "departure_s", "vehicleRefId"}, ...]
    vehicle_type: str
    run_time_s: int

    def to_metadata_dict(self):
        """Dicionário estruturado de metadados da rota para inspeção/serialização."""
        return {
            "route_index": self.index,
            "line_id": self.line_id,
            "line_name": self.line_name,
            "route_id": self.route_id,
            "description": self.description,
            "transport_mode": self.transport_mode,
            "route_profile": [
                {
                    "refId": ref,
                    "arrivalOffset": to_hms(a),
                    "departureOffset": to_hms(d),
                    "arrival_s": a,
                    "departure_s": d,
                    "awaitDeparture": aw,
                }
                for ref, a, d, aw in self.route_profile
            ],
            "links": list(self.links),
            "original_departures": [dict(dep) for dep in self.original_departures],
            "vehicle_type": self.vehicle_type,
            "run_time_s": self.run_time_s,
        }


@dataclass
class Config:
    """Parâmetros de modelagem em nível de rota (faixas horárias e limites de frota)."""
    bands: list = field(default_factory=lambda: [(0, 9), (9, 16), (16, 24)])  # faixas h, em horas
    nmax_factor: float = 1.5     # n_max da rota = max(min_n_max, ceil(fator * n_base_max))
    min_n_max: int = 3           # limite superior mínimo por rota (garante margem {1, 2, 3} em rotas de 1 ônibus)
    b_min: int = 1               # piso de ônibus em (rota, faixa) ativa com serviço
    b_max: Optional[int] = None  # teto global opcional por (rota, faixa) (None = sem teto extra)
    min_gap_s: int = 30          # folga mínima de terminal (s) entre viagens do mesmo veículo


class Baseline:
    """Lê ``schedule.xml`` e ``vehicles.xml`` em nível de ``<transitRoute>`` e deriva o espaço base.

    Atributos principais:
        routes                lista determinística de ``RouteMeta`` (tamanho ``R``)
        route_metadata        dict ``route_index -> {line_id, route_id, description, route_profile,
                              links, original_departures, ...}``
        route_ids             lista dos ``transitRoute/@id`` na ordem dos índices ``0..R-1``
        route_keys            lista de ``(line_id, route_id)`` na ordem ``0..R-1``
        ri                    ``{(line_id, route_id): route_index}``
        lines                 lista ordenada dos ``transitLine/@id`` presentes no arquivo
        line_routes           ``{line_id: [route_index, ...]}``
        physical_itineraries  ``{(description, tuple(stop_ids), tuple(links)): [route_index, ...]}``
        R, H                  nº de rotas e de faixas horárias (``L`` é alias para ``R``)
        mask[r, h]            True se a rota ``r`` possui partidas na baseline na faixa ``h``
        c0[r, h]              nº de partidas originais da rota ``r`` na faixa ``h``
        n_base[r, h]          frota base da rota ``r`` na faixa ``h`` (0 onde ``~mask``)
        window[(r, h)]        ``(w0, W)`` início (s) e duração periódica (s) da janela de serviço
        n_max                 vetor ``(R,)`` com o limite superior ``B_max`` de cada rota
        run_time_s            vetor ``(R,)`` com o tempo de percurso (s) de cada rota
        fingerprint           md5 curto de ``schedule + vehicles + Config`` (chave de cache)
    """

    def __init__(self, schedule_path, vehicles_path, cfg=None):
        self.cfg = cfg or Config()
        self.tree = etree.parse(str(schedule_path), PARSER)
        self.vtree = etree.parse(str(vehicles_path), PARSER)

        vroot = self.vtree.getroot()
        self.veh_type = {v.get("id"): v.get("type") for v in vroot.iter(f"{{{VEH_NS}}}vehicle")}
        vtypes = [vt.get("id") for vt in vroot.iter(f"{{{VEH_NS}}}vehicleType")]
        self._default_vtype = vtypes[0] if vtypes else "bus"

        self._build_skeleton()
        self._read_routes()
        self.R = len(self.routes)
        self.H = len(self.cfg.bands)
        self._derive()

        # identifica ESTE cenário + configuração; evita misturar resultados em cache de disco
        h = hashlib.md5()
        for p in (schedule_path, vehicles_path):
            h.update(Path(p).read_bytes())
        h.update(repr(self.cfg).encode())
        self.fingerprint = h.hexdigest()[:12]

    @property
    def L(self):
        """Alias de compatibilidade para ``R`` (número de rotas do cromossomo)."""
        return self.R

    def key(self, y, n=None, seed=None):
        """Chave de cache do indivíduo ``M`` ou ``(y, n)`` NESTE cenário."""
        return phenotype_key(y, n, seed, mask=self.mask, tag=self.fingerprint)

    # -------------------------------------------------------------- utilidades
    def band_of(self, sec):
        """Índice da faixa horária a que pertence um horário (em segundos)."""
        h = sec / 3600.0
        for i, (a, b) in enumerate(self.cfg.bands):
            if a <= h < b:
                return i
        return len(self.cfg.bands) - 1       # horários >= última borda caem na última faixa

    # ----------------------------------------------------------------- leitura
    def _build_skeleton(self):
        """Pré-serializa o esqueleto do schedule (stops + minimalTransferTimes, sem transitLines)
        para acelerar ``decode()`` quando ``R`` é grande (ex.: 1463 rotas)."""
        skel = etree.fromstring(etree.tostring(self.tree.getroot()))
        for ln in list(skel.findall("transitLine")):
            skel.remove(ln)
        self._skeleton_bytes = etree.tostring(skel)

    def _read_routes(self):
        """Extrai todos os elementos ``<transitRoute>`` de ``schedule.xml`` com indexação determinística."""
        raw = []
        self.line_names = {}
        order_idx = 0
        for ln in self.tree.getroot().findall("transitLine"):
            lid = ln.get("id")
            lname = ln.get("name")
            if lid not in self.line_names:
                self.line_names[lid] = lname
            for rt in ln.findall("transitRoute"):
                rid = rt.get("id")
                desc = (rt.findtext("description") or "").strip()
                mode = (rt.findtext("transportMode") or "bus").strip()

                rp_el = rt.find("routeProfile")
                prof = []
                if rp_el is not None:
                    for s in rp_el.findall("stop"):
                        a, d = stop_offsets(s)
                        prof.append((s.get("refId"), a, d, s.get("awaitDeparture", "true")))
                if not prof:
                    raise ValueError(f"rota {rid} (linha {lid}) sem paradas em <routeProfile>")

                route_el = rt.find("route")
                links = [lk.get("refId") for lk in route_el.findall("link")] if route_el is not None else []

                deps = []
                deps_el = rt.find("departures")
                if deps_el is not None:
                    for dep in deps_el.findall("departure"):
                        t_hms = dep.get("departureTime")
                        deps.append({
                            "id": dep.get("id"),
                            "departureTime": t_hms,
                            "departure_s": to_s(t_hms),
                            "vehicleRefId": dep.get("vehicleRefId"),
                        })
                deps.sort(key=lambda d: (d["departure_s"], d["id"] or ""))

                vcounts = collections.Counter(
                    self.veh_type.get(d["vehicleRefId"], self._default_vtype) for d in deps
                )
                vtype = vcounts.most_common(1)[0][0] if vcounts else self._default_vtype
                rt_s = int(prof[-1][1])

                raw.append((lid, rid, order_idx, lname, desc, mode, prof, links, deps, vtype, rt_s))
                order_idx += 1

        if not raw:
            raise ValueError("nenhum elemento <transitRoute> encontrado no schedule.xml")

        # Ordenação determinística por (transitLine/@id, transitRoute/@id, ordem_xml)
        raw.sort(key=lambda item: (item[0], item[1], item[2]))

        self.routes = []
        self.route_metadata = {}
        self.ri = {}
        self.route_index_by_id = {}
        self.line_routes = collections.defaultdict(list)
        self.physical_itineraries = collections.defaultdict(list)

        for idx, (lid, rid, _ord, lname, desc, mode, prof, links, deps, vtype, rt_s) in enumerate(raw):
            meta = RouteMeta(
                index=idx,
                line_id=lid,
                line_name=lname,
                route_id=rid,
                description=desc,
                transport_mode=mode,
                route_profile=prof,
                links=links,
                original_departures=deps,
                vehicle_type=vtype,
                run_time_s=rt_s,
            )
            self.routes.append(meta)
            self.route_metadata[idx] = meta.to_metadata_dict()
            self.ri[(lid, rid)] = idx
            self.route_index_by_id.setdefault(rid, idx)
            self.line_routes[lid].append(idx)
            itin_key = (desc, tuple(p[0] for p in prof), tuple(links))
            self.physical_itineraries[itin_key].append(idx)

        self.lines = sorted(self.line_routes)
        self.route_ids = [r.route_id for r in self.routes]
        self.route_keys = [(r.line_id, r.route_id) for r in self.routes]
        self.route_vtype = [r.vehicle_type for r in self.routes]
        self.run_time_s = np.array([r.run_time_s for r in self.routes], dtype=int)
        self.line_routes = dict(self.line_routes)
        self.physical_itineraries = dict(self.physical_itineraries)

        # Indexação determinística dos K itinerários físicos distintos (para headway de corredor e surrogate)
        ordered_itins = sorted(self.physical_itineraries.items(), key=lambda kv: (kv[0][0], kv[1][0]))
        self.K = len(ordered_itins)
        self.itinerary_routes = [list(rs) for _, rs in ordered_itins]
        self.itinerary_names = [
            key[0] or self.routes[rs[0]].route_id for key, rs in ordered_itins
        ]
        self.route_itinerary = np.empty(len(self.routes), dtype=int)
        for k, rs in enumerate(self.itinerary_routes):
            for r in rs:
                self.route_itinerary[r] = k

    # --------------------------------------------------------------- derivações
    def _derive(self):
        """Deriva máscara, ``c0``, ``n_base``, janelas de serviço e ``n_max`` por ``(rota, faixa)``."""
        R, H, cfg = self.R, self.H, self.cfg
        self.mask = np.zeros((R, H), dtype=bool)
        self.c0 = np.zeros((R, H), dtype=int)
        self.n_base = np.zeros((R, H), dtype=int)
        self.window = {}
        self.route_band_deps = {}

        for r, meta in enumerate(self.routes):
            by_h = collections.defaultdict(list)
            for dep in meta.original_departures:
                by_h[self.band_of(dep["departure_s"])].append(dep)

            for h in range(H):
                ds = by_h.get(h)
                if not ds:
                    continue
                self.mask[r, h] = True
                self.route_band_deps[(r, h)] = ds
                times = sorted(d["departure_s"] for d in ds)
                c = len(times)
                self.c0[r, h] = c
                w0, w1 = times[0], times[-1]
                if c > 1:
                    # duração periódica: com c partidas, intervalo = (w1 - w0)/(c - 1) -> W = intervalo * c
                    W = float((w1 - w0) * c / (c - 1))
                else:
                    # rota com 1 partida na faixa: janela = max(10 min, tempo_percurso + folga)
                    W = float(max(600, meta.run_time_s + cfg.min_gap_s))
                self.window[(r, h)] = (w0, W)

                # n_base = média de veículos distintos ativos por hora na faixa
                act = collections.defaultdict(set)
                for dep in ds:
                    t0 = dep["departure_s"]
                    fim = t0 + meta.run_time_s
                    for hh in range(t0 // 3600, fim // 3600 + 1):
                        act[hh].add(dep["vehicleRefId"])
                nb = max(1, round(float(np.mean([len(v) for v in act.values()]))))
                self.n_base[r, h] = nb

        # Janela periódica por (itinerário físico, faixa) para cálculo real de headway de corredor
        self.itinerary_window = {}
        for k, rs in enumerate(self.itinerary_routes):
            for h in range(H):
                times = sorted(
                    d["departure_s"]
                    for r in rs
                    for d in self.route_band_deps.get((r, h), ())
                )
                if not times:
                    continue
                c = len(times)
                if c > 1:
                    W = float((times[-1] - times[0]) * c / (c - 1))
                else:
                    W = float(max(600, int(self.run_time_s[rs[0]]) + cfg.min_gap_s))
                self.itinerary_window[(k, h)] = (times[0], W)

        # n_max por rota: max(min_n_max, ceil(nmax_factor * max_h n_base[r, h]))
        n_max = []
        for r in range(R):
            peak = int(self.n_base[r].max()) if self.mask[r].any() else 1
            hi = max(int(cfg.min_n_max), int(math.ceil(cfg.nmax_factor * max(1, peak))))
            if cfg.b_max is not None:
                hi = min(hi, int(cfg.b_max))
            n_max.append(max(int(cfg.b_min), hi))
        self.n_max = np.array(n_max, dtype=int)

    # ----------------------------------------------------------------- genótipo
    def encode_baseline_matrix(self):
        """Matriz ``M0`` ``(R, 1 + H)`` da baseline: todas as rotas ativas e ``n = n_base``."""
        y = np.ones(self.R, dtype=int)
        n = np.where(self.mask, self.n_base, 0).astype(int)
        return np.hstack([y[:, None], n])

    def encode_baseline(self):
        """Par ``(y0, n0)`` equivalente à baseline (colunas 0 e 1..H de ``encode_baseline_matrix``)."""
        M = self.encode_baseline_matrix()
        return M[:, 0].copy(), M[:, 1:].copy()


def run_time(base, r, _dir=None, _h=None):
    """Tempo de percurso (s) da rota ``r`` (chegada na última parada do ``routeProfile``)."""
    return int(base.run_time_s[int(r)])


_run_time = run_time          # nome antigo, mantido por compatibilidade


def route_band_count(base, r, h, nn):
    """Número de partidas geradas para a rota ``r`` na faixa ``h`` com ``nn`` ônibus."""
    nn = int(nn)
    if nn <= 0 or not base.mask[r, h]:
        return 0
    return max(1, round(float(base.c0[r, h]) * nn / max(int(base.n_base[r, h]), 1)))


def route_band_headway(base, r, h, nn):
    """Headway exato (s) da rota ``r`` na faixa ``h`` com ``nn`` ônibus (O(1), idêntico a ``plan``)."""
    count = route_band_count(base, r, h, nn)
    if count <= 0:
        return float("inf")
    return float(base.window[(r, h)][1]) / count


def plan(base, y, n=None):
    """Calcula as partidas decodificadas SEM escrever XML (usado em Z2, headway e testes).

    Aceita ``plan(base, M)`` (matriz ``R × (1+H)`` ou ``Individual``) ou ``plan(base, y, n)``.

    Para cada rota ativa (``M[r, 0] == 1``) e cada faixa ``h`` com serviço (``mask[r, h]``):
      1. ``count = max(1, round(c0[r, h] * nn / n_base[r, h]))`` (frequência ∝ frota alocada);
      2. ``hw = W / count``;
      3. ``cycle = nn * hw`` (tempo até o mesmo veículo ``b_k`` voltar a operar nesta rota);
      4. o veículo ``k = i % nn`` realiza as partidas ``i = 0, ..., count - 1`` em ``w0 + i * hw``.

    Retorna ``(deps, warn)``:
      * ``deps``: lista de dicts ``{r, line, route_id, h, dep(s), veh, idx}``
      * ``warn``: lista de ``(route_id, h, cycle_min, run_time_min)`` quando um veículo
        faria mais de uma viagem com ciclo menor que ``run_time + min_gap_s``.
    """
    y_raw, n_raw = _split_yn(y, n)
    y_arr = np.asarray(y_raw)
    n_arr = np.asarray(n_raw)
    deps, warn = [], []

    for r in range(base.R):
        if not y_arr[r]:
            continue                                   # máscara de ativação: rota desativada -> 0 partidas
        meta = base.routes[r]
        rt_s = int(base.run_time_s[r])
        for h in range(base.H):
            if not base.mask[r, h]:
                continue
            nn = int(n_arr[r, h])
            if nn <= 0:
                continue
            w0, W = base.window[(r, h)]
            count = route_band_count(base, r, h, nn)
            hw = W / count
            cycle = nn * hw
            if count > nn and cycle < rt_s + base.cfg.min_gap_s:
                warn.append((meta.route_id, h, round(cycle / 60.0, 1), round(rt_s / 60.0, 1)))
            for i in range(count):
                k = i % nn
                t = w0 + i * hw
                veh = f"r{r}_h{h}_b{k}"
                deps.append(dict(r=r, line=meta.line_id, route_id=meta.route_id, h=h, dep=t, veh=veh, idx=i))
    return deps, warn


def decode(base, y, n=None, out_dir=None, empty_inactive=False, pretty_print=False):
    """Escreve ``out_dir/transitSchedule.xml`` e ``out_dir/transitVehicles.xml`` válidos no DTD MATSim.

    Aceita:
      * ``decode(base, y, n, out_dir)``
      * ``decode(base, M, out_dir)`` ou ``decode(base, ind, out_dir=...)``

    Regras de integridade (``transitSchedule_v2.dtd``):
      * Qualquer ``<transitRoute>`` com ``M[i, 0] == 0`` (ou sem partidas) é omitida;
      * Se TODAS as ``<transitRoute>`` de um ``<transitLine>`` forem desativadas, o elemento
        pai ``<transitLine>`` vazio é removido (salvo ``empty_inactive=True``);
      * Para cada ``<transitRoute>`` ativa, preserva integralmente ``arrivalOffset``,
        ``departureOffset`` e ``awaitDeparture`` do ``<routeProfile>`` original, os ``<link>``
        de ``<route>`` e gera ``<departure>`` com ``vehicleRefId`` válidos presentes em
        ``transitVehicles.xml``;
      * Remove ``<stopFacility>`` e ``<minimalTransferTimes>/<relation>`` órfãos.

    Retorna relatório ``{n_departures, n_vehicles, n_active_routes, n_active_lines, infeasible_cycles}``.
    """
    # Permite chamar decode(base, M, out_dir) além de decode(base, y, n, out_dir)
    if out_dir is None:
        if isinstance(n, (str, Path)):
            out_dir, n = n, None
        else:
            raise TypeError("informe out_dir: decode(base, y, n, out_dir) ou decode(base, M, out_dir)")

    y_raw, n_raw = _split_yn(y, n)
    y_arr = (np.asarray(y_raw) != 0).astype(int)
    n_arr = np.asarray(n_raw, dtype=int)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    deps, warn = plan(base, y_arr, n_arr)

    root = etree.fromstring(base._skeleton_bytes)
    tree = etree.ElementTree(root)

    by_route = collections.defaultdict(list)
    for d in deps:
        by_route[d["r"]].append(d)

    used_veh = collections.OrderedDict()
    n_active_routes = 0
    n_active_lines = 0

    for lid in base.lines:
        child_routes = [r for r in base.line_routes[lid] if y_arr[r] and by_route.get(r)]
        if not child_routes:
            if empty_inactive:
                attrs = {"id": lid}
                if base.line_names.get(lid) is not None:
                    attrs["name"] = base.line_names[lid]
                etree.SubElement(root, "transitLine", **attrs)
            continue

        attrs = {"id": lid}
        if base.line_names.get(lid) is not None:
            attrs["name"] = base.line_names[lid]
        line_el = etree.SubElement(root, "transitLine", **attrs)
        n_active_lines += 1

        for r in child_routes:
            meta = base.routes[r]
            ds = sorted(by_route[r], key=lambda z: (z["dep"], z["h"], z["idx"]))
            rt_el = etree.SubElement(line_el, "transitRoute", id=meta.route_id)
            if meta.description:
                etree.SubElement(rt_el, "description").text = meta.description
            etree.SubElement(rt_el, "transportMode").text = meta.transport_mode

            rp_el = etree.SubElement(rt_el, "routeProfile")
            for ref, a, dd, aw in meta.route_profile:
                etree.SubElement(
                    rp_el,
                    "stop",
                    refId=ref,
                    arrivalOffset=to_hms(a),
                    departureOffset=to_hms(dd),
                    awaitDeparture=aw,
                )

            if meta.links:
                route_el = etree.SubElement(rt_el, "route")
                for lk in meta.links:
                    etree.SubElement(route_el, "link", refId=lk)

            dep_el = etree.SubElement(rt_el, "departures")
            for x in ds:
                dep_id = f"{meta.route_id}_h{x['h']}_{x['idx']:03d}"
                etree.SubElement(
                    dep_el,
                    "departure",
                    id=dep_id,
                    departureTime=to_hms(x["dep"]),
                    vehicleRefId=x["veh"],
                )
                used_veh[x["veh"]] = meta.vehicle_type
            n_active_routes += 1

    # Remove stopFacility e minimalTransferTimes não referenciados por nenhuma rota ativa
    paradas_usadas = {s.get("refId") for s in root.findall(".//routeProfile/stop")}
    bloco_paradas = root.find("transitStops")
    if bloco_paradas is not None:
        for parada in list(bloco_paradas.findall("stopFacility")):
            if parada.get("id") not in paradas_usadas:
                bloco_paradas.remove(parada)

    bloco_transf = root.find("minimalTransferTimes")
    if bloco_transf is not None:
        for rel in list(bloco_transf.findall("relation")):
            if rel.get("fromStop") not in paradas_usadas or rel.get("toStop") not in paradas_usadas:
                bloco_transf.remove(rel)
        if len(bloco_transf) == 0:
            root.remove(bloco_transf)

    tree.write(
        str(out / "transitSchedule.xml"),
        pretty_print=pretty_print,
        xml_declaration=True,
        encoding="UTF-8",
        doctype=DOCTYPE,
    )

    # Arquivo de veículos: mantém vehicleType originais e lista apenas os veículos usados
    vroot = etree.fromstring(etree.tostring(base.vtree.getroot()))
    for v in list(vroot.findall(f"{{{VEH_NS}}}vehicle")):
        vroot.remove(v)
    for vid, vt in used_veh.items():
        etree.SubElement(vroot, f"{{{VEH_NS}}}vehicle", id=vid, type=vt)
    etree.ElementTree(vroot).write(
        str(out / "transitVehicles.xml"),
        pretty_print=pretty_print,
        xml_declaration=True,
        encoding="UTF-8",
    )

    return dict(
        n_departures=len(deps),
        n_vehicles=len(used_veh),
        n_active_routes=n_active_routes,
        n_active_lines=n_active_lines,
        infeasible_cycles=warn,
    )
