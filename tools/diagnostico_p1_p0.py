import csv
import gzip
import math
import statistics
import sys
import xml.etree.ElementTree as ET
from collections import Counter


def analyze_events(events_path: str) -> None:
    opener = gzip.open if events_path.endswith(".gz") else open
    pt_drivers = set()
    pt_vehicles = set()
    wait_start = {}
    waits_min = []
    boardings_by_band = Counter()

    with opener(events_path, "rb") as f:
        for _, elem in ET.iterparse(f, events=("end",)):
            if elem.tag != "event":
                continue
            ev_type = elem.attrib.get("type")
            t = float(elem.attrib.get("time", 0.0))

            if ev_type == "TransitDriverStarts":
                pt_drivers.add(elem.attrib.get("driverId"))
                pt_vehicles.add(elem.attrib.get("vehicleId"))
            elif ev_type == "waitingForPt":
                agent = elem.attrib.get("agent") or elem.attrib.get("person")
                if agent and agent not in pt_drivers:
                    wait_start[agent] = t
            elif ev_type == "PersonEntersVehicle":
                person = elem.attrib.get("person")
                veh = elem.attrib.get("vehicle")
                if person in pt_drivers or (pt_vehicles and veh not in pt_vehicles):
                    elem.clear()
                    continue
                if person in wait_start:
                    waits_min.append((t - wait_start.pop(person)) / 60.0)
                    hour = t / 3600.0
                    if hour < 9.0:
                        band = "Faixa 0 (00-09h)"
                    elif hour < 16.0:
                        band = "Faixa 1 (09-16h)"
                    else:
                        band = "Faixa 2 (16-24h)"
                    boardings_by_band[band] += 1
            elem.clear()

    print("=== EMBARQUES POR FAIXA HORÁRIA (R01) ===")
    for band in ["Faixa 0 (00-09h)", "Faixa 1 (09-16h)", "Faixa 2 (16-24h)"]:
        print(f"  {band}: {boardings_by_band[band]}")
    print(f"  Agentes que ficaram esperando sem embarcar: {len(wait_start)}")

    if len(waits_min) >= 2:
        mean_w = statistics.mean(waits_min)
        sd_w = statistics.stdev(waits_min)
        cv_w = sd_w / mean_w if mean_w > 0 else float("nan")
        n_target = math.ceil((1.96 * cv_w / 0.05) ** 2) if mean_w > 0 else 0
        print("\n=== ESPERA E POPULAÇÃO-ALVO (R02) ===")
        print(f"  Embarques medidos: {len(waits_min)}")
        print(f"  Z1 médio (min): {mean_w:.3f} | DP (min): {sd_w:.3f} | CV_w: {cv_w:.3f}")
        print(f"  População-alvo N (95% conf., erro 5%): >= {n_target}")


def analyze_scorestats(scorestats_path: str) -> None:
    print("\n=== CURVA DE CONVERGÊNCIA - scorestats.csv (R04) ===")
    with open(scorestats_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        rows = list(reader)
    for row in rows:
        it = row.get("ITERATION", "?")
        exe = row.get("avg. EXECUTED", "?")
        best = row.get("avg. BEST", "?")
        print(f"  it={it:>3} | avg.EXECUTED={exe} | avg.BEST={best}")


if __name__ == "__main__":
    analyze_events(sys.argv[1])
    if len(sys.argv) > 2:
        analyze_scorestats(sys.argv[2])