"""Codificador/decodificador: cromossomo (y, n)  <->  transitSchedule.xml + vehicles.xml.

POR QUE ISTO EXISTE
-------------------
O MATSim só lê arquivos XML; o algoritmo evolutivo só manipula números. O
decodificador é o "tradutor" entre os dois:

    Individual (y, n) --decode--> transitSchedule.xml + transitVehicles.xml --> MATSim

SEMÂNTICA DO GENE n[l, h]
-------------------------
Número de ônibus em operação na linha ``l`` durante a faixa horária ``h``.
A frequência é PROPORCIONAL a n e o tempo de ciclo é constante:

    nº de partidas por sentido  =  viagens_da_baseline * n / n_base
    intervalo entre partidas    =  janela / nº de partidas

Ou seja: dobrar a frota dobra a frequência (cada ônibus continua levando o mesmo
tempo para fazer a volta). Isso torna n uma variável com efeito causal direto.

O QUE O SCHEDULE REAL TEM (descoberto ao analisar os arquivos)
--------------------------------------------------------------
* É um horário REALIZADO: 1 ``transitRoute`` por viagem, 1 partida por rota,
  id no formato ``<linha>_<veículo>_<nº da viagem>_<sentido>`` (sentido I ou V).
* Cada (linha, sentido) tem UMA sequência de paradas e UM traçado (links); só os
  tempos de viagem variam de viagem para viagem.
* Os veículos já encadeiam viagens (I, V, I, V...). O decodificador reproduz isso.

REGULARIZAÇÃO (importante para o artigo)
----------------------------------------
O decodificador gera partidas IGUALMENTE ESPAÇADAS. O horário real é irregular
(CV do intervalo 0,4-0,8). Logo ``decode(encode(real))`` != ``real``: use a
baseline REGULARIZADA como referência da restrição de Score, nunca o real.
"""
import collections
import hashlib
import re
import statistics as st
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from lxml import etree

from individual import phenotype_key

# Parser seguro: não baixa DTD da internet e aguenta arquivos grandes (6 MB+).
PARSER = etree.XMLParser(load_dtd=False, no_network=True, huge_tree=True)
DOCTYPE = '<!DOCTYPE transitSchedule SYSTEM "http://www.matsim.org/files/dtd/transitSchedule_v2.dtd">'
VEH_NS = "http://www.matsim.org/files/dtd"          # namespace do arquivo de veículos
# id de rota real, ex.: "0116_20416_1_I" -> linha, veículo, nº da viagem, sentido
ID_RE = re.compile(r"^(\d+)_(\d+)_(\d+)_([IV])$")


def to_s(hms):
    """'05:28:28' -> 19708 (segundos desde 00:00; aceita horas >= 24)."""
    h, m, s = hms.split(":")
    return int(h) * 3600 + int(m) * 60 + int(s)


def to_hms(sec):
    """19708 -> '05:28:28' (inverso de ``to_s``)."""
    sec = int(round(sec))
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def stop_offsets(stop):
    """(chegada_s, partida_s) de um elemento <stop> do routeProfile.

    O MATSim costuma OMITIR ``arrivalOffset`` na 1ª parada e ``departureOffset`` na
    última; o atributo que falta copia o outro. Sem nenhum dos dois, o schedule é inválido.
    """
    a, d = stop.get("arrivalOffset"), stop.get("departureOffset")
    if a is None and d is None:
        raise ValueError(f"parada {stop.get('refId')} sem arrivalOffset nem departureOffset")
    a = a if a is not None else d
    d = d if d is not None else a
    return to_s(a), to_s(d)


@dataclass
class Trip:
    """Uma viagem real lida do schedule."""
    line: str        # ex.: 'line_0116'
    dir: str         # 'I' ou 'V'
    dep: int         # horário de partida (s)
    veh: str         # veículo que a fez
    profile: list    # [(refId da parada, chegada_s, partida_s, awaitDeparture)]
    links: list      # ids dos links do traçado


@dataclass
class Config:
    """Parâmetros de modelagem (todos decisões de projeto, ajuste à vontade)."""
    bands: list = field(default_factory=lambda: [(0, 9), (9, 16), (16, 24)])  # faixas h, em horas
    nmax_factor: float = 1.5   # n_max da linha = ceil(fator * máximo de n observado na baseline)
    min_gap_s: int = 30        # folga mínima de terminal (s) em cada ponta da volta


class Baseline:
    """Lê o schedule/veículos REAIS e deriva tudo de que o decodificador precisa.

    Atributos principais depois de construído:
        lines      lista ordenada dos ids de linha (define o índice l)
        L, H       nº de linhas e de faixas
        mask[l,h]  True se a baseline tem serviço da linha l na faixa h
                   (onde é False o gene não existe: a linha não opera ali)
        dirs_h     sentidos COM viagens na baseline, por (l, h) (só onde mask é True);
                   o decodificador não inventa partidas num sentido que não opera na faixa
        n_base     n da baseline (ônibus médios ativos por hora)
        c0         viagens por sentido na baseline, por (l, h) (média dos sentidos em dirs_h)
        window     (w0, W) por (l, h): início e duração da janela de serviço, medidos no
                   1º sentido de dirs_h (o mesmo que o ``plan`` usa para começar)
        fingerprint  md5 curto do schedule + veículos + Config (entra na chave de cache)
        n_max      limite superior de n por linha (vetor de L)
        profile    perfil de paradas mediano por (l, sentido, faixa)
    """

    def __init__(self, schedule_path, vehicles_path, cfg=None):
        self.cfg = cfg or Config()
        self.tree = etree.parse(str(schedule_path), PARSER)    # guardado para copiar paradas
        self.vtree = etree.parse(str(vehicles_path), PARSER)   # guardado para copiar tipos
        # veículo -> tipo ('onibus', 'carrinho', ...)
        self.veh_type = {v.get("id"): v.get("type") for v in self.vtree.getroot().iter(f"{{{VEH_NS}}}vehicle")}
        self._read_trips()
        self.lines = sorted({t.line for t in self.trips})
        self.L, self.H = len(self.lines), len(self.cfg.bands)
        self._derive()
        # identifica ESTE cenário + configuração; evita misturar resultados em cache de disco
        h = hashlib.md5()
        for p in (schedule_path, vehicles_path):
            h.update(Path(p).read_bytes())
        h.update(repr(self.cfg).encode())
        self.fingerprint = h.hexdigest()[:12]

    def key(self, y, n, seed=None):
        """Chave de cache do indivíduo (y, n) NESTE cenário: ignora dormentes e genes sem máscara."""
        return phenotype_key(y, n, seed, mask=self.mask, tag=self.fingerprint)

    # -------------------------------------------------------------- utilidades
    def band_of(self, sec):
        """Índice da faixa horária a que pertence um horário (em segundos)."""
        h = sec / 3600
        for i, (a, b) in enumerate(self.cfg.bands):
            if a <= h < b:
                return i
        return len(self.cfg.bands) - 1       # tudo após a última borda cai na última faixa

    # ----------------------------------------------------------------- leitura
    def _read_trips(self):
        """Percorre o XML e monta a lista de ``Trip``; valida a premissa de traçado único."""
        self.trips = []
        self.line_dirs = collections.defaultdict(set)    # linha -> {'I','V'} existentes
        for ln in self.tree.getroot().iter("transitLine"):
            for rt in ln.iter("transitRoute"):
                m = ID_RE.match(rt.get("id"))
                if not m:
                    raise ValueError(f"id de rota fora do padrão: {rt.get('id')}")
                prof = []
                for s in rt.find("routeProfile"):
                    a, d = stop_offsets(s)
                    prof.append((s.get("refId"), a, d, s.get("awaitDeparture", "true")))
                links = [l.get("refId") for l in rt.find("route")]
                for d in rt.find("departures"):
                    self.trips.append(Trip(ln.get("id"), m.group(4), to_s(d.get("departureTime")),
                                           d.get("vehicleRefId"), prof, links))
                self.line_dirs[ln.get("id")].add(m.group(4))
        # Premissa: cada (linha, sentido) tem UMA sequência de paradas e UM traçado.
        # Se falhar, o decodificador (que usa um modelo único por sentido) estaria errado.
        by = collections.defaultdict(set)
        for t in self.trips:
            by[(t.line, t.dir)].add((tuple(p[0] for p in t.profile), tuple(t.links)))
        bad = {k: len(v) for k, v in by.items() if len(v) > 1}
        if bad:
            raise ValueError(f"mais de um traçado por (linha, sentido): {bad}")

    # --------------------------------------------------------------- derivações
    def _derive(self):
        """Calcula máscara, n_base, janelas, perfis medianos, n_max e tipo de veículo."""
        L, H, cfg = self.L, self.H, self.cfg
        self.li = {l: i for i, l in enumerate(self.lines)}          # id da linha -> índice
        li = self.li

        # 1) agrupa as viagens reais por (linha, sentido, faixa)
        g = collections.defaultdict(list)
        for t in self.trips:
            g[(li[t.line], t.dir, self.band_of(t.dep))].append(t)
        self.groups = g

        # 2) molde do traçado por (linha, sentido): links e paradas (iguais em todas as viagens)
        self.route_template = {}
        for l, d in {(a, b) for a, b, _ in g}:
            ref = next(t for t in self.trips if li[t.line] == l and t.dir == d)
            self.route_template[(l, d)] = (ref.links, [p[0] for p in ref.profile], [p[3] for p in ref.profile])

        # 3) perfil de tempos MEDIANO por (linha, sentido, faixa); h=None é o fallback do dia todo.
        #    A mediana por parada preserva a ordem (offsets continuam crescentes).
        self.profile = {}
        for (l, d, h), ts in g.items():
            self.profile[(l, d, h)] = self._median_profile(ts)
        for l, d in self.route_template:
            allt = [t for t in self.trips if li[t.line] == l and t.dir == d]
            self.profile[(l, d, None)] = self._median_profile(allt)

        # 4) por (linha, faixa): máscara, viagens, janela de serviço e n_base
        self.mask = np.zeros((L, H), bool)
        self.c0 = np.zeros((L, H))
        self.n_base = np.zeros((L, H), int)
        self.window = {}
        self.dirs_h = {}
        for l in range(L):
            for h in range(H):
                # só os sentidos que TÊM viagens nesta faixa: um sentido vazio não entra na
                # média (senão c0 cairia pela metade) e o plan não inventa partidas nele.
                dirs = [d for d in sorted(self.line_dirs[self.lines[l]]) if g.get((l, d, h))]
                if not dirs:
                    continue                                   # sem serviço: gene inexistente
                ds = [g[(l, d, h)] for d in dirs]
                cnt = [len(x) for x in ds]
                self.mask[l, h] = True
                self.dirs_h[(l, h)] = dirs
                self.c0[l, h] = max(1, round(sum(cnt) / len(cnt)))   # média entre os sentidos ativos
                # janela medida no 1º sentido (o plan começa por ele): evita deslocar a fase
                ref = ds[0]
                times = sorted(t.dep for t in ref)
                w0, w1 = times[0], times[-1]
                c = len(times)
                # W = duração "periódica": com c partidas o espaçamento é (w1-w0)/(c-1);
                # W = espaçamento * c, de modo que intervalo = W / contagem.
                W = (w1 - w0) * c / (c - 1) if c > 1 else 600.0
                self.window[(l, h)] = (w0, W)
                # n_base = média de veículos DISTINTOS ativos por hora (só horas com serviço).
                act = collections.defaultdict(set)
                for d_ in ds:
                    for t in d_:
                        fim = t.dep + self.profile[(l, t.dir, h)][-1][1]
                        for hh in range(t.dep // 3600, fim // 3600 + 1):
                            act[hh].add(t.veh)
                self.n_base[l, h] = max(1, round(np.mean([len(v) for v in act.values()])))

        # 5) n_max por linha: fator * maior n_base daquela linha
        self.n_max = np.array([max(1, int(np.ceil(cfg.nmax_factor * self.n_base[l].max()))) for l in range(L)])

        # 6) tipo de veículo dominante da linha (simplificação: há 'onibus' e 'carrinho')
        self.line_vtype = {}
        for l in self.lines:
            c = collections.Counter(self.veh_type[t.veh] for t in self.trips if t.line == l)
            self.line_vtype[l] = c.most_common(1)[0][0]

    @staticmethod
    def _median_profile(ts):
        """Perfil de paradas com a mediana (por parada) dos offsets das viagens ``ts``."""
        n = len(ts[0].profile)
        out = []
        for i in range(n):
            a = int(st.median(t.profile[i][1] for t in ts))     # chegada
            d = int(st.median(t.profile[i][2] for t in ts))     # partida
            out.append((ts[0].profile[i][0], a, max(a, d), ts[0].profile[i][3]))
        return out

    # ----------------------------------------------------------------- genótipo
    def encode_baseline(self):
        """Genótipo (y, n) equivalente à baseline: todas as linhas ativas e n = n_base.

        Onde ``mask`` é False (sem serviço) o gene vale 1 mas é ignorado pelo decodificador.
        """
        y = np.ones(self.L, int)
        n = np.where(self.mask, self.n_base, 1).astype(int)
        return y, n


def run_time(base, l, d, h):
    """Tempo de percurso (s) = chegada na última parada do perfil mediano.

    Se (l, d, h) não tem viagens na baseline, usa o perfil do dia todo (h=None).
    """
    prof = base.profile.get((l, d, h)) or base.profile[(l, d, None)]
    return prof[-1][1]


_run_time = run_time          # nome antigo, mantido por compatibilidade


def plan(base, y, n):
    """Calcula as partidas decodificadas SEM escrever XML (rápido; usado em testes e Z2).

    Para cada linha ativa e faixa com serviço:
      1. nº de partidas  = c0 * n / n_base                  (frequência ∝ n)
      2. intervalo (hw)  = W / nº de partidas
      3. ciclo da frota  = n * hw  (constante em n: é o tempo para um ônibus dar a volta)
      4. folga no terminal (gap) = (ciclo - soma dos tempos de percurso) / nº de sentidos
         ativos na faixa (``base.dirs_h``)
      5. o ônibus k (= i mod n) faz as partidas i, i+n, i+2n...: ida, espera, volta, espera.

    Retorna (deps, warn):
      deps  lista de dicts {l, line, dir, h, dep(s), veh, idx}
      warn  faixas em que o ciclo calibrado é MENOR que ida+volta (dado inconsistente;
            aí a folga é forçada a ``min_gap_s`` e o ônibus se sobrepõe a si mesmo).
    """
    deps, warn = [], []
    for l, lid in enumerate(base.lines):
        if not y[l]:
            continue                                   # linha desativada: nenhuma partida
        for h in range(base.H):
            if not base.mask[l, h]:
                continue
            nn = int(n[l, h])
            w0, W = base.window[(l, h)]
            count = max(1, round(base.c0[l, h] * nn / base.n_base[l, h]))
            hw = W / count
            cycle = nn * hw
            dirs = base.dirs_h[(l, h)]                 # só sentidos que operam nesta faixa
            rt = {d: run_time(base, l, d, h) for d in dirs}
            gap = (cycle - sum(rt.values())) / len(dirs)
            if gap < base.cfg.min_gap_s:
                warn.append((lid, h, round(cycle / 60, 1), round(sum(rt.values()) / 60, 1)))
                gap = base.cfg.min_gap_s
            for i in range(count):
                k = i % nn                              # ônibus responsável por esta partida
                t = w0 + i * hw                         # saída do 1º sentido
                veh = f"{lid}_h{h}_b{k}"                # id sintético: linha, faixa, ônibus
                for d in dirs:
                    deps.append(dict(l=l, line=lid, dir=d, h=h, dep=t, veh=veh, idx=i))
                    t += rt[d] + gap                    # próxima ponta: percurso + folga
    return deps, warn


def decode(base, y, n, out_dir, empty_inactive=False):
    """Escreve ``out_dir/transitSchedule.xml`` e ``out_dir/transitVehicles.xml``.

    * Copia o schedule original e mantém TODAS as paradas (stopFacility); troca só as linhas.
    * Linha com y=0 é OMITIDA (``empty_inactive=True`` a mantém sem partidas, caso o
      MATSim reclame de referências a ela).
    * Gera uma ``transitRoute`` por (linha, sentido, faixa) com todas as partidas dela.
    * ``transitVehicles.xml`` preserva os ``vehicleType`` originais e lista só os
      veículos sintéticos realmente usados.
    Retorna um relatório {n_departures, n_vehicles, infeasible_cycles}.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    deps, warn = plan(base, y, n)

    # cópia profunda da árvore original (preserva stopFacilities e cabeçalho)
    tree = etree.ElementTree(etree.fromstring(etree.tostring(base.tree.getroot())))
    root = tree.getroot()
    for ln in root.findall("transitLine"):
        root.remove(ln)

    by = collections.defaultdict(list)                  # (l, sentido, faixa) -> partidas
    for d in deps:
        by[(d["l"], d["dir"], d["h"])].append(d)

    used_veh = collections.OrderedDict()                # veículos efetivamente usados -> tipo
    for l, lid in enumerate(base.lines):
        if not y[l] and not empty_inactive:
            continue
        line = etree.SubElement(root, "transitLine", id=lid)
        if not y[l]:
            continue
        for d in sorted(base.line_dirs[lid]):
            for h in range(base.H):
                ds = by.get((l, d, h))
                if not ds:
                    continue
                links, _, _ = base.route_template[(l, d)]
                prof = base.profile.get((l, d, h)) or base.profile[(l, d, None)]
                rid = f"{lid.replace('line_', '')}_{d}_h{h}"
                rt = etree.SubElement(line, "transitRoute", id=rid)
                etree.SubElement(rt, "description").text = f"{lid}_dir:{d}_band:{h}"
                etree.SubElement(rt, "transportMode").text = "bus"
                rp = etree.SubElement(rt, "routeProfile")
                for ref, a, dd, aw in prof:
                    etree.SubElement(rp, "stop", refId=ref, arrivalOffset=to_hms(a),
                                     departureOffset=to_hms(dd), awaitDeparture=aw)
                r = etree.SubElement(rt, "route")
                for lk in links:
                    etree.SubElement(r, "link", refId=lk)
                dp = etree.SubElement(rt, "departures")
                for x in sorted(ds, key=lambda z: z["dep"]):
                    etree.SubElement(dp, "departure", id=f"{rid}_{x['idx']:03d}",
                                     departureTime=to_hms(x["dep"]), vehicleRefId=x["veh"])
                    used_veh[x["veh"]] = base.line_vtype[lid]
    paradas_usadas = {s.get("refId") for s in root.findall(".//routeProfile/stop")}
    bloco_paradas = root.find("transitStops")
    if bloco_paradas is not None:
        for parada in list(bloco_paradas.findall("stopFacility")):
            if parada.get("id") not in paradas_usadas:
                bloco_paradas.remove(parada)

    bloco_transf = root.find("minimalTransferTimes")
    if bloco_transf is not None:
        for rel in list(bloco_transf.findall("relation")):
            if (rel.get("fromStop") not in paradas_usadas
                    or rel.get("toStop") not in paradas_usadas):
                bloco_transf.remove(rel)
                
    tree.write(str(out / "transitSchedule.xml"), pretty_print=True, xml_declaration=True,
               encoding="UTF-8", doctype=DOCTYPE)

    # arquivo de veículos: mantém vehicleType, troca as instâncias pelas sintéticas
    vroot = etree.fromstring(etree.tostring(base.vtree.getroot()))
    for v in vroot.findall(f"{{{VEH_NS}}}vehicle"):
        vroot.remove(v)
    for vid, vt in used_veh.items():
        etree.SubElement(vroot, f"{{{VEH_NS}}}vehicle", id=vid, type=vt)
    etree.ElementTree(vroot).write(str(out / "transitVehicles.xml"), pretty_print=True,
                                   xml_declaration=True, encoding="UTF-8")
    return dict(n_departures=len(deps), n_vehicles=len(used_veh), infeasible_cycles=warn)
