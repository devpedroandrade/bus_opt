"""Indivíduo (cromossomo) do algoritmo evolutivo em nível de ROTAS (``<transitRoute>``).

Representação matricial
-----------------------
Cada indivíduo é representado por uma matriz bidimensional ``M`` de inteiros com
dimensões **R × (1 + H)**, onde:

* **R** (linhas): número de rotas de ônibus (``<transitRoute>``) extraídas do
  ``schedule.xml`` e mapeadas de forma determinística por ``i in {0, ..., R-1}``;
* **Coluna 0** (``M[:, 0]``, acessada também como ``ind.y``): gene binário
  ``{0, 1}`` que ativa (``1``) ou desativa (``0``) a rota ``i``;
* **Colunas 1..H** (``M[:, 1:]``, acessadas também como ``ind.n``): genes inteiros
  ``>= 0`` que definem a quantidade de ônibus ativos / viagens alocadas para a
  rota ``i`` em cada faixa horária ``h in {0, ..., H-1}``.

GENÓTIPO x FENÓTIPO (Máscara de Ativação)
-----------------------------------------
* **Genótipo**: matriz crua ``M`` armazenada e manipulada pelos operadores.
* **Fenótipo**: matriz efetiva ``M_eff`` com ``M_eff[i, 0] = 1 if M[i, 0] != 0 else 0``
  e ``M_eff[i, 1:] = M_eff[i, 0] * M[i, 1:]`` (zerando ainda células onde ``mask``
  for False).

Quando ``M[i, 0] = 0`` (rota desativada), a frota efetiva da rota ``i`` é ``0`` em
todas as faixas durante a decodificação e avaliação, independentemente dos valores
armazenados nas colunas ``1..H`` (genes dormentes). Dois genótipos diferentes com
o mesmo fenótipo geram a mesma chave MD5 (``phenotype_key``).
"""
import hashlib

import numpy as np


def _split_yn(y_or_matrix, n=None):
    """Aceita matriz ``M`` (R, 1+H), ``Individual`` ou par ``(y, n)`` -> ``(y, n)``."""
    if n is None:
        if isinstance(y_or_matrix, Individual):
            return y_or_matrix.y, y_or_matrix.n
        mat = np.asarray(y_or_matrix)
        if mat.ndim != 2 or mat.shape[1] < 2:
            raise ValueError(f"matriz de cromossomo deve ter forma (R, 1+H) com H>=1; recebido {mat.shape}")
        return mat[:, 0], mat[:, 1:]
    return y_or_matrix, n


def phenotype_key(y, n=None, seed=None, mask=None, tag=""):
    """Chave estável (md5) do FENÓTIPO + semente. ÚNICA implementação do projeto.

    Aceita ``phenotype_key(M, seed=..., mask=..., tag=...)`` (matriz ``R x (1+H)``
    ou ``Individual``) ou ``phenotype_key(y, n, seed=..., mask=..., tag=...)``.

    Entram na chave apenas as informações que mudam o que o MATSim recebe:
    * ``y = M[:, 0]`` (binário) e ``n_eff = y[:, None] * M[:, 1:]``;
    * ``mask`` (opcional, ``Baseline.mask``): células ``(rota, faixa)`` sem serviço
      na baseline são ignoradas pelo decodificador e zeradas antes do hash;
    * ``seed``: semente do MATSim;
    * ``tag``: identifica o cenário/configuração (``Baseline.fingerprint`` / ``Evaluator.tag``).

    Os arrays são serializados em int64 little-endian: a chave independe do SO/dtype.
    """
    y_raw, n_raw = _split_yn(y, n)
    y_arr = (np.asarray(y_raw) != 0).astype("<i8")
    n_arr = np.asarray(n_raw).astype("<i8")
    n_eff = y_arr[:, None] * n_arr
    if mask is not None:
        n_eff = np.where(np.asarray(mask, bool), n_eff, 0).astype("<i8")
    payload = b"|".join([
        np.asarray(n_eff.shape, dtype="<i8").tobytes(),
        y_arr.tobytes(),
        n_eff.tobytes(),
        str(seed).encode(),
        str(tag).encode(),
    ])
    return hashlib.md5(payload).hexdigest()[:16]


def _check(cond, msg):
    """Como ``assert``, mas NÃO some com ``python -O``; continua levantando AssertionError."""
    if not cond:
        raise AssertionError(msg)


def _broadcast_bounds(bound, R, H):
    """Converte escalar, vetor ``(R,)`` ou matriz ``(R, H)`` em matriz ``(R, H)`` de inteiros."""
    arr = np.asarray(bound, dtype=int)
    if arr.ndim == 0:
        return np.broadcast_to(arr, (R, H))
    if arr.ndim == 1:
        if arr.shape[0] != R:
            raise AssertionError(f"limite 1D deve ter tamanho R={R}; recebido {arr.shape}")
        return np.broadcast_to(arr[:, None], (R, H))
    if arr.shape != (R, H):
        raise AssertionError(f"limite 2D deve ter forma ({R}, {H}); recebido {arr.shape}")
    return arr


class Individual:
    """Cromossomo matricial ``M`` de dimensões ``(R, 1 + H)`` (rotas × [ativação | faixas]).

    Pode ser construído com:
      * ``Individual(M)`` — matriz 2D ``(R, 1 + H)``;
      * ``Individual(y, n)`` — vetor binário ``(R,)`` e matriz inteira ``(R, H)``.

    Os dados são copiados na criação: modificar o array de entrada depois não altera
    o indivíduo (evita aliasing entre pais e filhos).
    """

    def __init__(self, y_or_matrix, n=None):
        if n is None:
            if isinstance(y_or_matrix, Individual):
                mat = y_or_matrix.matrix.copy()
            else:
                mat = np.array(y_or_matrix, dtype=int, copy=True)
            if mat.ndim != 2 or mat.shape[1] < 2:
                raise ValueError(f"matriz do cromossomo deve ter forma (R, 1+H) com H>=1; recebido {mat.shape}")
            self.matrix = mat
        else:
            y_arr = np.asarray(y_or_matrix, dtype=int)
            n_arr = np.asarray(n, dtype=int)
            if y_arr.ndim != 1 or n_arr.ndim != 2 or y_arr.shape[0] != n_arr.shape[0]:
                raise ValueError(f"formas incompatíveis: y={y_arr.shape}, n={n_arr.shape}")
            self.matrix = np.hstack([y_arr[:, None], n_arr]).astype(int, copy=True)

    @classmethod
    def from_matrix(cls, M):
        """Constrói um indivíduo a partir da matriz ``M`` de forma ``(R, 1 + H)``."""
        return cls(M)

    # ------------------------------------------------------------ visões/dimensões
    @property
    def M(self):
        """Matriz completa ``(R, 1 + H)`` do cromossomo."""
        return self.matrix

    @property
    def shape(self):
        """Dimensão ``(R, 1 + H)`` da matriz do cromossomo."""
        return self.matrix.shape

    @property
    def R(self):
        """Número de rotas (linhas da matriz)."""
        return int(self.matrix.shape[0])

    @property
    def L(self):
        """Alias de compatibilidade para ``R`` (número de rotas)."""
        return self.R

    @property
    def H(self):
        """Número de faixas horárias (colunas 1..H)."""
        return int(self.matrix.shape[1] - 1)

    @property
    def y(self):
        """Coluna 0: vetor binário ``(R,)`` de ativação das rotas (visão sobre ``matrix``)."""
        return self.matrix[:, 0]

    @y.setter
    def y(self, value):
        self.matrix[:, 0] = np.asarray(value, dtype=int)

    @property
    def n(self):
        """Colunas 1..H: matriz inteira ``(R, H)`` de frota por rota e faixa (visão sobre ``matrix``)."""
        return self.matrix[:, 1:]

    @n.setter
    def n(self, value):
        self.matrix[:, 1:] = np.asarray(value, dtype=int)

    def to_matrix(self):
        """Cópia da matriz ``(R, 1 + H)`` do genótipo."""
        return self.matrix.copy()

    # ------------------------------------------------------------------ fenótipo
    def phenotype_matrix(self, mask=None):
        """Retorna cópia da matriz efetiva ``M_eff`` ``(R, 1 + H)`` com máscara de ativação aplicada.

        Se ``M[i, 0] == 0``, toda a linha ``M_eff[i, 1:]`` vale ``0``. O genótipo não é alterado.
        """
        y_act = (self.y != 0).astype(int)
        n_eff = y_act[:, None] * self.n
        if mask is not None:
            n_eff = np.where(np.asarray(mask, bool), n_eff, 0)
        return np.hstack([y_act[:, None], n_eff]).astype(int)

    def phenotype(self, mask=None):
        """Retorna ``(y_act, n_eff)`` como cópias; o genótipo NÃO é alterado."""
        eff = self.phenotype_matrix(mask=mask)
        return eff[:, 0].copy(), eff[:, 1:].copy()

    # --------------------------------------------------------------- chave/cache
    def key(self, seed=None, mask=None, tag=""):
        """Impressão digital (md5) do FENÓTIPO (ver ``phenotype_key``)."""
        return phenotype_key(self.y, self.n, seed, mask, tag)

    # ------------------------------------------------------- vetor plano (pymoo)
    def to_vector(self):
        """Vetor plano ``M.ravel()`` de tamanho ``R * (1 + H)`` (formato usado pelo pymoo)."""
        return self.matrix.ravel().copy()

    @classmethod
    def from_vector(cls, v, R, H):
        """Inverso de ``to_vector``: reconstrói a matriz ``(R, 1 + H)``."""
        arr = np.asarray(v, dtype=int).reshape(int(R), 1 + int(H))
        return cls(arr)

    def copy(self):
        return Individual(self.matrix)

    # ----------------------------------------------------------------- validação
    def validate(self, n_max, r_min=1, r_max=None, n_min=None, mask=None, max_fleet=None):
        """Levanta AssertionError se o indivíduo violar as regras de coerência/domínio.

        * Coluna 0 binária em ``{0, 1}``;
        * Colunas ``1..H`` inteiras ``>= 0`` e ``<= n_max``;
        * Para rotas ativas (``M[i, 0] == 1``) em faixas com serviço (``mask[i, h]``),
          ``n_min <= M[i, h] <= n_max`` (se ``n_min`` for None, exige ``>= 1``);
        * Total de rotas ativas em ``[r_min, r_max]``;
        * Se ``max_fleet`` for fornecido, frota efetiva por faixa ``<= max_fleet``.
        """
        R, H = self.R, self.H
        n_max_mat = _broadcast_bounds(n_max, R, H)
        r_max = R if r_max is None else r_max
        _check(np.issubdtype(self.matrix.dtype, np.integer), "matriz deve conter inteiros")
        _check(set(np.unique(self.y)) <= {0, 1}, "coluna 0 (y) deve conter só 0 e 1")
        _check(int(self.n.min()) >= 0, "colunas 1..H (n) devem ser >= 0")
        _check(bool((self.n <= n_max_mat).all()), "n acima de n_max (B_max) da rota")

        svc = np.ones((R, H), bool) if mask is None else np.asarray(mask, bool)
        act = (self.y == 1)[:, None] & svc
        lo_mat = np.ones((R, H), dtype=int) if n_min is None else _broadcast_bounds(n_min, R, H)
        if act.any():
            _check(bool((self.n[act] >= lo_mat[act]).all()), "n abaixo de n_min (B_min) em rota ativa")

        _check(r_min <= int(self.y.sum()) <= r_max, "número de rotas ativas fora de [R_min, R_max]")
        if max_fleet is not None:
            _, n_eff = self.phenotype(mask=mask)
            cap = np.asarray(max_fleet, dtype=int)
            _check(bool((n_eff.sum(axis=0) <= cap).all()), "frota efetiva excede max_fleet global")
        return True

    def __eq__(self, other):
        if not isinstance(other, Individual):
            return NotImplemented
        return np.array_equal(self.matrix, other.matrix)

    __hash__ = None          # mutável: não use Individual como chave de dict; use ``key()``
