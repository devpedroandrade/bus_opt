"""Testes da inferência estatística (src/stats.py): A12, Holm, Mann–Whitney, Wilcoxon e comparação por pares."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import stats as S


def test_a12_valores_conhecidos():
    assert S.a12([1, 2, 3], [4, 5, 6]) == 0.0
    assert S.a12([4, 5, 6], [1, 2, 3]) == 1.0
    assert S.a12([1, 2, 3], [1, 2, 3]) == pytest.approx(0.5)
    assert S.a12([2], [1, 2, 3]) == pytest.approx((1 + 0.5) / 3)           # 1 vitória e 1 empate em 3 pares
    assert np.isnan(S.a12([], [1]))
    # simetria: A12(x, y) + A12(y, x) = 1
    x, y = [1.0, 4.0, 4.0, 7.0], [2.0, 4.0, 9.0]
    assert S.a12(x, y) + S.a12(y, x) == pytest.approx(1.0)


def test_rotulos_de_efeito_de_vargha_delaney():
    assert S.a12_label(0.5) == "desprezível" and S.a12_label(0.55) == "desprezível"
    assert S.a12_label(0.60) == "pequeno" and S.a12_label(0.40) == "pequeno"
    assert S.a12_label(0.66) == "médio" and S.a12_label(0.80) == "grande" and S.a12_label(0.05) == "grande"
    assert S.a12_label(float("nan")) == "n/d"


def test_holm_ajusta_na_ordem_certa_e_preserva_nan():
    adj = S.holm([0.01, 0.04, 0.03])
    np.testing.assert_allclose(adj, [0.03, 0.06, 0.06])                      # 3*0.01, max(2*0.03, ·), max(1*0.04, ·)
    assert np.all(adj >= np.array([0.01, 0.04, 0.03]))                        # nunca menor que o p bruto
    assert S.holm([0.9, 0.8]).max() <= 1.0
    out = S.holm([0.01, float("nan"), 0.02])
    assert np.isnan(out[1]) and out[0] == pytest.approx(0.02) and out[2] == pytest.approx(0.02)
    assert np.isnan(S.holm([float("nan")])).all()


def test_min_p_exact_mostra_por_que_poucas_sementes_nao_bastam():
    assert S.min_p_exact(3, 3) == pytest.approx(0.1)
    assert S.min_p_exact(4, 4) == pytest.approx(2 / 70)
    assert S.min_p_exact(5, 5) < 0.01
    assert S.min_p_exact(1, 1) == 1.0                                        # com 1 semente nada é significativo
    assert S.min_p_exact(20, 20) < 1e-10
    assert np.isnan(S.min_p_exact(0, 5))


def test_mann_whitney_e_wilcoxon_casos_de_borda():
    assert S.mann_whitney([1, 1, 1], [1, 1, 1]) == 1.0                       # o scipy devolve NaN nesse caso
    assert S.mann_whitney(np.arange(10), np.arange(10) + 100) < 0.001
    assert S.mann_whitney(np.arange(10), np.arange(10)) > 0.9
    assert np.isnan(S.mann_whitney([], [1, 2]))
    assert S.wilcoxon_paired([1, 2, 3], [1, 2, 3]) == 1.0                    # diferenças todas nulas
    assert S.wilcoxon_paired(np.arange(10.0), np.arange(10.0) + 1 + 0.01 * np.arange(10)) < 0.01
    with pytest.raises(ValueError, match="pareadas"):
        S.wilcoxon_paired([1, 2], [1, 2, 3])


def test_summarize_e_bootstrap():
    sm = S.summarize([1, 2, 3, 4, 5, np.nan, np.inf])
    assert sm["n"] == 5 and sm["mean"] == 3.0 and sm["median"] == 3.0
    assert sm["q1"] == 2.0 and sm["q3"] == 4.0
    assert sm["ci_lo"] <= sm["median"] <= sm["ci_hi"]
    assert S.summarize([2.0])["std"] == 0.0 and np.isnan(S.summarize([2.0])["ci_lo"])
    assert S.summarize([])["n"] == 0
    assert S.bootstrap_ci(np.arange(30.0), seed=1) == S.bootstrap_ci(np.arange(30.0), seed=1)     # reprodutível


def _amostras(rng, n=20):
    return {
        "nsga2": {s: v for s, v in enumerate(rng.normal(0.50, 0.02, n))},
        "moead": {s: v for s, v in enumerate(rng.normal(0.40, 0.02, n))},       # claramente pior
        "sg-nsga2": {s: v for s, v in enumerate(rng.normal(0.50, 0.02, n))},    # igual ao nsga2
    }


def test_compare_algorithms_detecta_diferenca_real_e_nao_inventa_outra():
    rows = S.compare_algorithms(_amostras(np.random.default_rng(0)), higher_is_better=True,
                                order=["nsga2", "moead", "sg-nsga2"])
    by = {(r["a"], r["b"]): r for r in rows}
    assert len(rows) == 3
    r = by[("nsga2", "moead")]
    assert r["significativo"] and r["melhor"] == "a" and r["a12"] > 0.9 and r["efeito"] == "grande"
    assert r["teste"] == "Mann–Whitney U" and r["n_a"] == r["n_b"] == 20 and r["p_holm"] >= r["p"]
    assert by[("moead", "sg-nsga2")]["melhor"] == "b"
    iguais = by[("nsga2", "sg-nsga2")]
    assert not iguais["significativo"] and iguais["melhor"] == "" and iguais["p_holm"] > 0.05


def test_compare_algorithms_respeita_o_sentido_da_metrica():
    amostras = _amostras(np.random.default_rng(1))
    # para uma métrica "menor é melhor" (IGD) os mesmos números invertem quem é melhor
    rows = {(r["a"], r["b"]): r for r in S.compare_algorithms(amostras, higher_is_better=False)}
    r = rows[("nsga2", "moead")]
    assert r["a12"] < 0.1 and r["melhor"] == "b"


def test_compare_algorithms_pareado_usa_so_as_sementes_em_comum():
    rng = np.random.default_rng(2)
    a = {s: 1.0 + 0.1 * s + rng.normal(0, 0.01) for s in range(12)}
    b = {s: v - 0.05 for s, v in a.items() if s != 11}                       # semente 11 só existe em a
    rows = S.compare_algorithms({"a": a, "b": b}, higher_is_better=True, paired=True)
    assert rows[0]["teste"] == "Wilcoxon (pareado)" and rows[0]["n_a"] == rows[0]["n_b"] == 11
    assert rows[0]["significativo"] and rows[0]["melhor"] == "a"
    assert rows[0]["min_p"] == pytest.approx(2 / 2**11)


def test_compare_algorithms_descarta_nao_finitos_e_poucas_sementes_nao_sao_significativas():
    rows = S.compare_algorithms({"a": {1: 0.9, 2: 0.8, 3: np.nan}, "b": {1: 0.1, 2: 0.2, 3: 0.3}})
    assert rows[0]["n_a"] == 2 and rows[0]["n_b"] == 3
    assert not rows[0]["significativo"] and rows[0]["min_p"] > 0.05           # com n=2/3 nenhum p chega a 5%
