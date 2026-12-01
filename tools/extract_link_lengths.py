"""Extrai só os comprimentos dos links usados pelo schedule (gera um CSV pequeno).

Uso:  python extract_link_lengths.py network.xml.gz schedule.xml link_lengths.csv
Lê a rede em streaming e libera cada <link> já processado (e seus irmãos anteriores),
então a memória fica praticamente constante mesmo com rede grande.
"""
import csv, gzip, sys
from lxml import etree


def _free(el):
    """Libera ``el`` e os irmãos anteriores. Só ``el.clear()`` deixaria os elementos vazios
    pendurados no pai (a memória cresceria com o nº de links)."""
    el.clear()
    parent = el.getparent()
    if parent is not None:
        while el.getprevious() is not None:
            del parent[0]


def used_links(schedule_path):
    ids = set()
    for _, el in etree.iterparse(schedule_path, tag="link", load_dtd=False, no_network=True, huge_tree=True):
        ids.add(el.get("refId"))
        _free(el)
    return ids


def link_lengths(net, wanted):
    """{link_id: comprimento em metros} para os ids em ``wanted``; lê ``net`` (.xml ou .xml.gz)."""
    opener = gzip.open if net.endswith(".gz") else open
    found = {}
    with opener(net, "rb") as f:
        for _, el in etree.iterparse(f, tag="link", load_dtd=False, no_network=True, huge_tree=True):
            if el.get("id") in wanted:
                found[el.get("id")] = float(el.get("length"))
            _free(el)
    return found


def _order(k):
    """Ordena ids numéricos pelo valor e os demais (ex.: 'pt_12') depois, em ordem alfabética."""
    return (0, int(k), "") if k.isdigit() else (1, 0, k)


def main(net, sched, out):
    want = used_links(sched)
    found = link_lengths(net, want)
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["link_id", "length_m"])
        for k in sorted(found, key=_order): w.writerow([k, found[k]])
    miss = want - set(found)
    print(f"{len(found)} links gravados em {out}; {len(miss)} do schedule não achados na rede")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("uso: python extract_link_lengths.py network.xml[.gz] schedule.xml link_lengths.csv")
    main(*sys.argv[1:4])
