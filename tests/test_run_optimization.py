"""Testes da CLI tools/run_optimization.py em modo --mock (sem MATSim/Java)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]

import run_optimization as RO  # noqa: E402

TODOS = ["nsga2", "moead", "sg-nsga2", "sg-moead"]
ROTULOS = ["NSGA-II", "MOEA/D", "SG-NSGA-II", "SG-MOEA/D"]


def _argv(tmp_path, algo, *extra):
    return [
        "--mock", "--scenario", str(ROOT / "scenario"), "--runs", str(tmp_path / "runs"),
        "--algo", algo, "--pop-size", "6", "--n-gen", "3", "--seeds", "1", *extra,
    ]


def _ids_gerados(out_dir):
    return sorted(p.name[len("opt_"):-len("_seed1.json")] for p in out_dir.glob("opt_*_seed1.json"))


def test_cli_all_roda_os_quatro_algoritmos_e_grava_saidas_consistentes(tmp_path):
    argv = _argv(tmp_path, "all")
    RO.main(argv)
    out = tmp_path / "runs" / "mock_opt"

    assert _ids_gerados(out) == sorted(TODOS)
    for algo in TODOS:
        data = json.loads((out / f"opt_{algo}_seed1.json").read_text())
        assert data["algorithm"] == algo
        assert data["seed"] == 1
        assert len(data["front_f"]) == len(data["front_genotypes"]) > 0

    summary = json.loads((out / "comparison_summary.json").read_text())
    assert [r["algorithm"] for r in summary] == TODOS
    assert [r["label"] for r in summary] == ROTULOS
    by_algo = {r["algorithm"]: r for r in summary}
    assert by_algo["sg-nsga2"]["n_total"] == by_algo["sg-moead"]["n_total"]
    assert by_algo["sg-nsga2"]["n_total"] < by_algo["nsga2"]["n_total"]
    assert by_algo["sg-moead"]["n_total"] < by_algo["moead"]["n_total"]


def test_cli_fronteiras_sg_confirmadas_por_avaliacao_real(tmp_path):
    argv = _argv(tmp_path, "sg")
    RO.main(argv)
    out = tmp_path / "runs" / "mock_opt"
    ev, _ = RO.build_evaluator(RO.parse(argv))

    for algo in ("sg-nsga2", "sg-moead"):
        data = json.loads((out / f"opt_{algo}_seed1.json").read_text())
        pop = [(np.asarray(g["y"]), np.asarray(g["n"])) for g in data["front_genotypes"]]
        for f_row, res in zip(data["front_f"], ev.evaluate_many(pop, workers=1, seed=ev.cfg.seed)):
            assert res.measured and res.feasible
            np.testing.assert_allclose(f_row, res.f)


@pytest.mark.parametrize(
    "algo,esperados",
    [
        ("exact", ["moead", "nsga2"]),
        ("sg", ["sg-moead", "sg-nsga2"]),
        ("sg-moead", ["sg-moead"]),
        ("nsga2", ["nsga2"]),
    ],
)
def test_cli_grupos_e_ids_individuais(tmp_path, algo, esperados):
    RO.main(_argv(tmp_path, algo))
    assert _ids_gerados(tmp_path / "runs" / "mock_opt") == esperados


def test_cli_opcoes_e_aliases_legados():
    args = RO.parse(["--sg-max-evals", "30", "--sg-beta", "0.8", "--sg-init-evals", "9", "--sg-evals-per-gen", "4",
                     "--sg-retrain-every", "3", "--n-neighbors", "7"])
    assert (args.sg_max_evals, args.sg_beta, args.sg_init_evals) == (30, 0.8, 9)
    assert (args.sg_evals_per_gen, args.sg_retrain_every, args.n_neighbors) == (4, 3, 7)
    assert args.algo == "exact"

    legado = RO.parse(["--saea-max-evals", "25", "--saea-beta", "0.2"])
    assert legado.sg_max_evals == 25 and legado.sg_beta == 0.2


@pytest.mark.parametrize("algo", ["saea", "both", "xyz"])
def test_cli_rejeita_algoritmos_fora_da_lista(algo):
    with pytest.raises(SystemExit):
        RO.parse(["--algo", algo])


def test_cli_orcamento_sg_configuravel(tmp_path):
    RO.main(_argv(tmp_path, "sg", "--sg-max-evals", "14", "--sg-init-evals", "8", "--sg-evals-per-gen", "3"))
    out = tmp_path / "runs" / "mock_opt"
    for algo in ("sg-nsga2", "sg-moead"):
        data = json.loads((out / f"opt_{algo}_seed1.json").read_text())
        assert data["n_evaluations"] <= 14
        assert data["gen_summary"][0]["n_eval"] == 8


# ----------------------------------------------------------------------------------------------
# Protocolo de comparação (auditoria, item 5)
# ----------------------------------------------------------------------------------------------
def _summary(runs_root):
    return json.loads((runs_root / "mock_opt" / "comparison_summary.json").read_text())


def test_cli_orcamento_dos_exatos_e_em_simulacoes_reais_distintas(tmp_path):
    RO.main(_argv(tmp_path, "exact", "--budget", "24"))
    out = tmp_path / "runs" / "mock_opt"
    for algo in ("nsga2", "moead"):
        d = json.loads((out / f"opt_{algo}_seed1.json").read_text())
        assert d["budget"] == 24 and d["stop_reason"] in ("budget", "max_gen", "stagnation")
        assert d["n_sim_at_budget"] <= 24
        if d["stop_reason"] == "budget":                         # gastou o orçamento inteiro, nem mais nem menos
            assert d["n_sim_at_budget"] == 24 and d["n_sim"] >= 24
        # o histórico guarda tudo, mas fronteira e contagens valem só até o orçamento
        assert max(r["n_sim"] for r in d["eval_log"]) == d["n_sim"]
        dentro = [r for r in d["eval_log"] if r["n_sim"] <= 24]
        assert d["n_evaluations"] == len(dentro) <= d["n_requests_total"]
        assert set(d["status"]["counts"]) == {"feasible", "sim_infeasible", "unmeasured", "static_infeasible", "failed"}
        assert sum(d["status"]["counts"].values()) == d["n_evaluations"]


def test_cli_sg_usa_a_metade_do_orcamento_por_padrao(tmp_path):
    RO.main(_argv(tmp_path, "all", "--budget", "24"))
    por_algo = {r["algorithm"]: r for r in _summary(tmp_path / "runs")}
    assert por_algo["sg-nsga2"]["n_sim_at_budget"] == por_algo["sg-moead"]["n_sim_at_budget"] == 12
    assert por_algo["nsga2"]["n_sim_at_budget"] <= 24 and por_algo["moead"]["n_sim_at_budget"] <= 24


def test_cli_cache_compartilhado_nao_altera_contagem_nem_fronteira(tmp_path):
    """Rodar depois de outro algoritmo (cache já cheio) não pode mudar contagem, fronteira nem métricas."""
    RO.main(_argv(tmp_path / "isolado", "moead", "--budget", "24"))
    RO.main(_argv(tmp_path / "herdando", "exact", "--budget", "24"))        # nsga2 enche o cache; moead herda
    a = json.loads((tmp_path / "isolado" / "runs" / "mock_opt" / "opt_moead_seed1.json").read_text())
    b = json.loads((tmp_path / "herdando" / "runs" / "mock_opt" / "opt_moead_seed1.json").read_text())
    assert a["n_sim"] == b["n_sim"] and a["n_sim_at_budget"] == b["n_sim_at_budget"]
    np.testing.assert_allclose(a["front_f"], b["front_f"])
    ra = {r["algorithm"]: r for r in _summary(tmp_path / "isolado" / "runs")}["moead"]
    rb = {r["algorithm"]: r for r in _summary(tmp_path / "herdando" / "runs")}["moead"]
    assert ra["hv"] == pytest.approx(rb["hv"]) and ra["n_total"] == rb["n_total"]


def test_cli_semente_do_matsim_varia_por_execucao_e_e_igual_entre_algoritmos(tmp_path):
    from protocol import matsim_seed_for_run

    argv = _argv(tmp_path, "sg")
    argv[argv.index("--seeds") + 1:argv.index("--seeds") + 2] = ["1", "2"]
    RO.main(argv)
    out = tmp_path / "runs" / "mock_opt"
    ms = {(a, s): json.loads((out / f"opt_{a}_seed{s}.json").read_text())["matsim_seed"]
          for a in ("sg-nsga2", "sg-moead") for s in (1, 2)}
    assert ms[("sg-nsga2", 1)] == ms[("sg-moead", 1)] == matsim_seed_for_run(1, avoid=[4711])
    assert ms[("sg-nsga2", 1)] != ms[("sg-nsga2", 2)]
    assert 4711 not in ms.values()                                              # nunca a da baseline


def test_cli_modo_de_semente_fixa_reproduz_o_comportamento_antigo(tmp_path):
    argv = _argv(tmp_path, "sg-nsga2", "--matsim-seed-mode", "fixed")
    argv[argv.index("--seeds") + 1:argv.index("--seeds") + 2] = ["1", "2"]
    RO.main(argv)
    out = tmp_path / "runs" / "mock_opt"
    assert {json.loads((out / f"opt_sg-nsga2_seed{s}.json").read_text())["matsim_seed"] for s in (1, 2)} == {4711}


def test_cli_sementes_sao_o_laco_externo(tmp_path):
    argv = _argv(tmp_path, "sg")
    argv[argv.index("--seeds") + 1:argv.index("--seeds") + 2] = ["1", "2"]
    RO.main(argv)
    ordem = [(r["seed"], r["algorithm"]) for r in _summary(tmp_path / "runs")]
    assert ordem == [(1, "sg-nsga2"), (1, "sg-moead"), (2, "sg-nsga2"), (2, "sg-moead")]


def test_cli_referencia_fixa_o_hv_nao_depende_de_quais_algoritmos_rodaram(tmp_path):
    """Antes, ideal/nadir saíam da união das fronteiras da invocação: o HV de A mudava se B entrasse."""
    RO.main(_argv(tmp_path / "so_um", "sg-nsga2"))
    RO.main(_argv(tmp_path / "dois", "sg"))
    a = {r["algorithm"]: r for r in _summary(tmp_path / "so_um" / "runs")}["sg-nsga2"]
    b = {r["algorithm"]: r for r in _summary(tmp_path / "dois" / "runs")}["sg-nsga2"]
    assert a["hv"] == pytest.approx(b["hv"], abs=1e-12) and a["hv"] > 0
    assert a["igd"] is None                                                     # sem fronteira congelada, sem IGD


def test_cli_reference_json_e_criado_uma_vez_e_nao_e_recalculado(tmp_path):
    RO.main(_argv(tmp_path, "sg-nsga2"))
    f = tmp_path / "runs" / "mock_opt" / "reference.json"
    antes = f.read_text()
    assert json.loads(antes)["source"] == "analytic"
    RO.main(_argv(tmp_path, "sg-nsga2", "--z1-bounds", "1", "2"))              # ignorado: o arquivo já existe
    assert f.read_text() == antes


def test_cli_novas_opcoes_e_padroes():
    args = RO.parse([])
    assert args.budget is None and args.matsim_seed_mode == "run" and args.min_seeds == 20
    assert args.max_gen_factor == 3.0 and args.patience == 5 and args.reference is None
    a2 = RO.parse(["--budget", "300", "--matsim-seed-mode", "fixed", "--z1-bounds", "0.5", "9", "--ref-measure-z1"])
    assert a2.budget == 300 and a2.matsim_seed_mode == "fixed" and a2.z1_bounds == [0.5, 9.0] and a2.ref_measure_z1
    with pytest.raises(SystemExit):
        RO.parse(["--matsim-seed-mode", "xyz"])
