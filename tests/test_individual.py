"""Testes da classe Individual (cromossomo). Rodar: python -m pytest tests -q"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from individual import Individual, phenotype_key

Y = np.array([1, 1, 0, 1])
N = np.array([[6, 4, 5], [8, 5, 7], [3, 2, 4], [4, 3, 2]])     # exemplo da figura (a)


def test_fenotipo_zera_linha_desativada():
    """A linha 3 (y=0) vira zeros no fenótipo; as demais ficam iguais."""
    _, n_eff = Individual(Y, N).phenotype()
    assert (n_eff[2] == 0).all()
    assert (n_eff[[0, 1, 3]] == N[[0, 1, 3]]).all()


def test_fenotipo_nao_altera_genotipo():
    """Os genes dormentes (3, 2, 4) continuam guardados após calcular o fenótipo."""
    ind = Individual(Y, N)
    ind.phenotype()
    assert (ind.n[2] == [3, 2, 4]).all()


def test_reativar_linha_restaura_dormentes():
    """Mutação de inversão: y3 0 -> 1 traz de volta os valores antigos (3, 2, 4)."""
    ind = Individual(Y, N)
    ind.y[2] = 1
    assert (ind.phenotype()[1][2] == [3, 2, 4]).all()


def test_chave_igual_para_mesmo_fenotipo():
    """Dormentes diferentes, fenótipo igual -> mesma chave (cache funciona)."""
    a = Individual(Y, N)
    n2 = N.copy(); n2[2] = [9, 1, 7]
    assert a.key() == Individual(Y, n2).key()


def test_chave_muda_com_fenotipo_e_semente():
    a = Individual(Y, N)
    n2 = N.copy(); n2[0, 0] += 1
    assert a.key() != Individual(Y, n2).key()
    assert a.key(seed=1) != a.key(seed=2)


def test_copia_na_criacao():
    """Mudar o array original não muda o indivíduo (sem aliasing)."""
    n = N.copy()
    ind = Individual(Y, n)
    n[0, 0] = 99
    assert ind.n[0, 0] == 6


def test_ida_e_volta_do_vetor_plano():
    ind = Individual(Y, N)
    assert Individual.from_vector(ind.to_vector(), 4, 3) == ind


def test_validate():
    assert Individual(Y, N).validate(n_max=10, r_min=1, r_max=4)
    with pytest.raises(AssertionError):
        Individual(Y, N).validate(n_max=7)                 # n=8 estoura o limite
    with pytest.raises(AssertionError):
        Individual(Y, N).validate(n_max=10, r_min=4)       # só 3 linhas ativas


def test_chave_ignora_genes_sem_mascara():
    """Gene de (linha, faixa) sem serviço (mask False) não muda o decodificador -> não muda a chave."""
    mask = np.ones_like(N, bool)
    mask[0, 2] = False
    n2 = N.copy()
    n2[0, 2] += 3
    assert Individual(Y, N).key(mask=mask) == Individual(Y, n2).key(mask=mask)
    assert Individual(Y, N).key() != Individual(Y, n2).key()          # sem máscara, a diferença conta


def test_chave_separa_cenarios():
    """O tag (fingerprint do cenário) impede reaproveitar cache de outro cenário/configuração."""
    assert Individual(Y, N).key(tag="a") != Individual(Y, N).key(tag="b")


def test_chave_independe_do_dtype():
    """int32 e int64 geram a mesma chave (md5 sobre bytes int64 little-endian)."""
    assert phenotype_key(Y.astype(np.int32), N.astype(np.int32), 1) == phenotype_key(Y, N, 1)


def test_chave_depende_da_forma():
    """(2x3) e (3x2) com os mesmos bytes não podem colidir."""
    assert phenotype_key([1, 1], np.arange(1, 7).reshape(2, 3)) != phenotype_key([1, 1, 1], np.arange(1, 7).reshape(3, 2))


def test_eq_com_outro_tipo():
    """Comparar com algo que não é Individual dá False, em vez de AttributeError."""
    assert (Individual(Y, N) == 3) is False
