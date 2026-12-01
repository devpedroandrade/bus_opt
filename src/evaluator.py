"""Peças do avaliador MATSim.

Esta primeira versão contém só o que NÃO depende de rodar o simulador:

* ``phenotype_key``  chave de cache por fenótipo (+ semente); é a MESMA função de
  ``individual.py`` (uma só implementação, reexportada aqui);
* ``write_config``   gera o config.xml de um indivíduo a partir do SEU config;
* ``load_link_lengths`` / ``route_lengths_m`` / ``fleet_km``  o objetivo Z2 (distância
  da frota), exato.

Ainda faltam (dependem de uma saída real do MATSim): chamar o simulador e extrair
espera média, score médio e passageiros sem PT dos arquivos de saída.
"""
import csv
from pathlib import Path

from lxml import etree

from individual import phenotype_key          # noqa: F401  (reexportada de propósito)

PARSER = etree.XMLParser(load_dtd=False, no_network=True, huge_tree=True)
CFG_DOCTYPE = '<!DOCTYPE config SYSTEM "http://www.matsim.org/files/dtd/config_v2.dtd">'


def write_config(template, run_dir, network, plans, seed=4711, last_iteration=None, threads=None,
                 overwrite_files=None):
    """Cria ``run_dir/config.xml`` copiando o config do usuário e trocando só o necessário.

    Troca (com caminhos ABSOLUTOS, para o MATSim rodar de qualquer pasta):
      transit.transitScheduleFile / vehiclesFile -> arquivos decodificados do indivíduo
      controller.outputDirectory                 -> run_dir/output
      network.inputNetworkFile, plans.inputPlansFile
      global.randomSeed (e opcionalmente lastIteration, numberOfThreads)
    Os OUTROS parâmetros terminados em ``File`` com caminho relativo (ex.:
    ``inputPersonAttributesFile``) são convertidos em absolutos, resolvidos a partir da
    pasta do template (é assim que o MATSim os lê). Sem isso quebrariam, porque o config
    gerado mora em ``run_dir``. Tudo o mais (scoring, STMStrategy, módulo STM...) é
    preservado como está.

    ``overwrite_files`` (opcional): valor de ``controller.overwriteFiles``
    (``failIfDirectoryExists`` | ``overwriteExistingFiles`` | ``deleteDirectoryIfExists``);
    use ``"deleteDirectoryIfExists"`` para poder reexecutar um indivíduo na mesma pasta.
    Confira o nome do parâmetro na sua versão do MATSim; se ele não existir no template, é criado.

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

    # demais arquivos do template: relativo ao config ORIGINAL -> absoluto
    for p in tree.iter("param"):
        name, val = p.get("name", ""), p.get("value")
        mod = (p.xpath("ancestor::module[1]/@name") or [""])[0]
        if (mod, name) in want or not name.endswith("File") or not val:
            continue
        if val.strip().lower() in ("null", "none") or "://" in val or Path(val).is_absolute():
            continue
        p.set("value", str((tdir / val).resolve()))

    if overwrite_files is not None:
        ctrl = tree.find("./module[@name='controller']")
        p = ctrl.find("param[@name='overwriteFiles']")
        if p is None:
            p = etree.SubElement(ctrl, "param", name="overwriteFiles")
        p.set("value", overwrite_files)

    out = run_dir / "config.xml"
    tree.write(str(out), pretty_print=True, xml_declaration=True, encoding="UTF-8", doctype=CFG_DOCTYPE)
    return out


def load_link_lengths(csv_path):
    """Lê o CSV gerado por ``tools/extract_link_lengths.py`` -> {link_id: metros}."""
    with open(csv_path) as f:
        return {r["link_id"]: float(r["length_m"]) for r in csv.DictReader(f)}


def route_lengths_m(base, lengths, pairs=None):
    """{(l, sentido): comprimento do traçado em metros}.

    ``pairs``: restringe a esses (l, sentido); None = todos os do schedule. Calcule UMA vez
    (``route_m = route_lengths_m(base, lengths)``) e passe a ``fleet_km`` para não refazer a
    soma a cada indivíduo. Levanta KeyError, listando os links, se faltar algum no CSV.
    """
    pairs = list(base.route_template) if pairs is None else list(pairs)
    out, missing = {}, set()
    for ld in pairs:
        links = base.route_template[ld][0]
        miss = [k for k in links if k not in lengths]
        if miss:
            missing.update(miss)
        else:
            out[ld] = sum(lengths[k] for k in links)
    if missing:
        raise KeyError(f"{len(missing)} link(s) do traçado sem comprimento no CSV "
                       f"(ex.: {sorted(missing)[:5]})")
    return out


def fleet_km(base, deps, lengths, route_m=None):
    """Z2 = distância total da frota (km), CALCULADA, sem simular.

    Soma, para cada partida decodificada (saída de ``decoder.plan``), o comprimento
    do traçado (soma dos links) do seu (linha, sentido). Como é uma função exata do
    fenótipo, NÃO deve ser aprendida pelo substituto neural.

    ``route_m``: resultado de ``route_lengths_m`` (opcional; sem ele, só os traçados que
    aparecem em ``deps`` são somados, então linhas desativadas não precisam ter links no CSV).
    """
    if route_m is None:
        route_m = route_lengths_m(base, lengths, {(x["l"], x["dir"]) for x in deps})
    return sum(route_m[(x["l"], x["dir"])] for x in deps) / 1000.0
