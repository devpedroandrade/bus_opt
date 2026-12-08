"""Gera um cenário SINTÉTICO compacto em nível de rotas (``<transitRoute>``) no padrão
MATSim ``transitSchedule_v2.dtd``, para testes de casos de borda que independem de ``scenario/``.

Estrutura gerada:
* 4 ``<transitLine>`` (``line_0116``, ``line_0200``, ``line_0300``, ``line_0400``);
* 8 ``<transitRoute>`` (sentidos ``I`` e ``V`` para cada linha, com ``<description>``,
  ``<transportMode>``, ``<routeProfile>``, ``<route>`` e múltiplas ``<departure>`` ao longo do dia);
* 1ª parada só com ``departureOffset`` e última só com ``arrivalOffset`` (caso de borda MATSim);
* Em ``one_way_line=True``, a rota ``0400_V`` não possui partidas na faixa 1 (9h–16h),
  testando ``mask[r, h] == False`` para uma rota específica.
"""
import gzip
import random
from pathlib import Path

LINES = [("0116", 8, 600, 2100), ("0200", 6, 900, 1800), ("0300", 4, 1200, 1500), ("0400", 5, 900, 1500)]
N_STOPS = 8


def _hms(s):
    s = int(s)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def build(out_dir, seed=1, one_way_line=True):
    """Escreve schedule.xml, vehicles.xml e network.xml.gz em ``out_dir``; devolve o Path."""
    rnd = random.Random(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stops = [f"s{i}" for i in range(12)]
    link_id, lengths, vid = 1000, {}, 20000
    sched = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<!DOCTYPE transitSchedule SYSTEM "http://www.matsim.org/files/dtd/transitSchedule_v2.dtd">',
        "<transitSchedule>",
        "<transitStops>",
    ]
    sched += [f'<stopFacility id="{s}" x="{i * 100}" y="0" linkRefId="{2000 + i}"/>' for i, s in enumerate(stops)]
    sched.append("</transitStops>")
    veh = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<vehicleDefinitions xmlns="http://www.matsim.org/files/dtd" '
        'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">',
        '<vehicleType id="onibus"><capacity><seats persons="40"/><standingRoom persons="30"/></capacity>'
        '<length meter="12"/></vehicleType>',
        '<vehicleType id="carrinho"><capacity><seats persons="10"/><standingRoom persons="5"/></capacity>'
        '<length meter="6"/></vehicleType>',
    ]
    for ln, nv, hw, rt in LINES:
        routes = {}
        for d in "IV":
            routes[d] = [str(link_id + k) for k in range(15)]
            link_id += 15
            for k in routes[d]:
                lengths[k] = rnd.uniform(150, 600)
        trips_by_dir = {"I": [], "V": []}
        for j in range(nv):
            vid += 1
            veh.append(f'<vehicle id="{vid}" type="{"carrinho" if ln == "0400" and j % 2 else "onibus"}"/>')
            t, d, k = 5 * 3600 + j * hw, "I", 1
            while t < 21 * 3600:
                run = rt + rnd.randint(-120, 120)
                if not (one_way_line and ln == "0400" and 9 * 3600 <= t < 16 * 3600 and d == "V"):
                    trips_by_dir[d].append((t, k, vid))
                t += run + rnd.randint(120, 400)
                d, k = ("V" if d == "I" else "I"), k + 1
        sched.append(f'<transitLine id="line_{ln}" name="{ln}">')
        for d in "IV":
            rid = f"{ln}_{d}"
            sched.append(f'<transitRoute id="{rid}">')
            sched.append(f"<description>line:{ln}_dir:{d}</description>")
            sched.append("<transportMode>bus</transportMode><routeProfile>")
            seq = stops[:N_STOPS] if d == "I" else stops[:N_STOPS][::-1]
            for i, s in enumerate(seq):
                a = int(rt * i / (N_STOPS - 1))
                attrs = []
                if i > 0:
                    attrs.append(f'arrivalOffset="{_hms(a)}"')
                if i < N_STOPS - 1:
                    attrs.append(f'departureOffset="{_hms(a + 20)}"')
                sched.append(f'<stop refId="{s}" {" ".join(attrs)} awaitDeparture="true"/>')
            sched.append("</routeProfile><route>" + "".join(f'<link refId="{x}"/>' for x in routes[d]) + "</route>")
            sched.append("<departures>")
            for idx, (t, _k, v) in enumerate(sorted(trips_by_dir[d])):
                sched.append(f'<departure id="{rid}_d{idx:03d}" departureTime="{_hms(t)}" vehicleRefId="{v}"/>')
            sched.append("</departures></transitRoute>")
        sched.append("</transitLine>")
    sched.append("</transitSchedule>")
    veh.append("</vehicleDefinitions>")
    (out / "schedule.xml").write_text("\n".join(sched))
    (out / "vehicles.xml").write_text("\n".join(veh))
    net = ['<?xml version="1.0"?>', '<network><nodes><node id="1" x="0" y="0"/></nodes><links>']
    net += [f'<link id="{k}" from="1" to="1" length="{v:.2f}"/>' for k, v in lengths.items()]
    net.append("</links></network>")
    with gzip.open(out / "network.xml.gz", "wt") as f:
        f.write("\n".join(net))
    return out
