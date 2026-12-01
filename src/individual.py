"""Indivíduo (cromossomo) do algoritmo evolutivo.

Representação (figura (a) do artigo)
------------------------------------
Um indivíduo z = (y | n) tem duas partes:

* ``y``: vetor de L bits.  y[l] = 1 -> a linha l está ATIVA; y[l] = 0 -> DESATIVADA.
* ``n``: tabela L x H de inteiros.  n[l, h] = número de ônibus da linha l na faixa
  horária h (ver ``decoder.py`` para o significado exato).

GENÓTIPO x FENÓTIPO
-------------------
* Genótipo = o que o algoritmo evolutivo guarda e modifica: (y, n) CRUS.
* Fenótipo = o que o simulador (e o substituto neural) realmente "enxerga":
  (y, n_eff), onde n_eff[l, h] = y[l] * n[l, h].

Quando y[l] = 0, os genes n[l, :] ficam "dormentes": continuam guardados no
genótipo (e voltam a valer se uma mutação reativar a linha), mas não afetam a
simulação. Por isso dois indivíduos com genótipos diferentes podem ter o MESMO
fenótipo - e devem receber a mesma avaliação (ver ``key``).
"""
import hashlib

import numpy as np


def phenotype_key(y, n, seed=None, mask=None, tag=""):
    """Chave estável (md5) do FENÓTIPO + semente. ÚNICA implementação do projeto.

    Entram na chave só as informações que mudam o que o MATSim recebe:

    * ``y`` e ``n_eff = y * n`` (genes dormentes de linhas desativadas não contam);
    * ``mask`` (opcional, ``Baseline.mask``): genes de (linha, faixa) SEM serviço na
      baseline são ignorados pelo decodificador, então também ficam fora da chave;
    * ``seed``: semente do MATSim;
    * ``tag``: identifica o cenário/configuração (use ``Baseline.fingerprint``) para
      que um cache em disco nunca misture resultados de cenários diferentes.

    Os arrays são serializados em int64 little-endian: a chave não depende do SO.
    """
    y = (np.asarray(y) != 0).astype("<i8")
    n = np.asarray(n).astype("<i8")
    n_eff = y[:, None] * n
    if mask is not None:
        n_eff = np.where(np.asarray(mask, bool), n_eff, 0).astype("<i8")
    payload = b"|".join([
        np.asarray(n_eff.shape, dtype="<i8").tobytes(),
        y.tobytes(),
        n_eff.tobytes(),
        str(seed).encode(),
        str(tag).encode(),
    ])
    return hashlib.md5(payload).hexdigest()[:16]


def _check(cond, msg):
    """Como ``assert``, mas NÃO some com ``python -O``; continua levantando AssertionError."""
    if not cond:
        raise AssertionError(msg)


class Individual:
    """Guarda (y, n) e oferece fenótipo, chave de cache e conversões.

    Os arrays são copiados na criação: mudar o objeto original depois não altera
    o indivíduo (evita o bug clássico de o filho "mutar o pai por referência").
    """

    def __init__(self, y, n):
        self.y = np.array(y, dtype=int)          # forma (L,)
        self.n = np.array(n, dtype=int)          # forma (L, H)

    # ------------------------------------------------------------------ fenótipo
    def phenotype(self):
        """Retorna (y, n_eff) como CÓPIAS; o genótipo NÃO é alterado.

        ``self.y[:, None]`` transforma o vetor (L,) numa coluna (L, 1); a
        multiplicação elemento a elemento "estica" (broadcasting) essa coluna
        pelas H faixas, zerando as linhas com y = 0. Custo: O(L*H).
        """
        return self.y.copy(), self.y[:, None] * self.n

    # --------------------------------------------------------------- chave/cache
    def key(self, seed=None, mask=None, tag=""):
        """Impressão digital (md5) do FENÓTIPO (ver ``phenotype_key``).

        Genótipos diferentes com o mesmo fenótipo geram a mesma chave, então um
        cache ``{chave: resultado}`` evita simular de novo a mesma rede de
        ônibus. Usa md5 (e não ``hash()``) porque ``hash()`` do Python muda a
        cada execução e não serve para cache em disco.

        ``seed``: inclua a semente do MATSim se o resultado depender dela.
        ``mask`` / ``tag``: passe ``base.mask`` e ``base.fingerprint`` para ignorar
        genes inexistentes e separar cenários (``Baseline.key`` já faz isso).
        """
        return phenotype_key(self.y, self.n, seed, mask, tag)

    # ------------------------------------------------------- vetor plano (pymoo)
    def to_vector(self):
        """[y_0..y_{L-1}, n_00, n_01, ..., n_{L-1,H-1}] - formato que o pymoo usa."""
        return np.concatenate([self.y, self.n.ravel()])

    @classmethod
    def from_vector(cls, v, L, H):
        """Inverso de ``to_vector``."""
        v = np.asarray(v).astype(int)
        return cls(v[:L], v[L:].reshape(L, H))

    def copy(self):
        return Individual(self.y, self.n)

    # ----------------------------------------------------------------- validação
    def validate(self, n_max, r_min=1, r_max=None):
        """Levanta AssertionError se o indivíduo violar as restrições simples.

        n_max: escalar ou vetor (L,) com o limite superior de n por linha.
        r_min/r_max: limites do número de linhas ativas (R_min <= soma(y) <= R_max).
        (Usa ``_check`` em vez de ``assert`` para valer também com ``python -O``.)
        """
        L, _ = self.n.shape
        n_max = np.broadcast_to(np.asarray(n_max), (L,))
        r_max = L if r_max is None else r_max
        _check(set(np.unique(self.y)) <= {0, 1}, "y deve conter só 0 e 1")
        _check(self.n.min() >= 1, "n deve ser >= 1 (gene dormente também)")
        _check((self.n <= n_max[:, None]).all(), "n acima de n_max da linha")
        _check(r_min <= self.y.sum() <= r_max, "número de linhas ativas fora de [R_min, R_max]")
        return True

    def __eq__(self, other):
        if not isinstance(other, Individual):
            return NotImplemented
        return np.array_equal(self.y, other.y) and np.array_equal(self.n, other.n)

    __hash__ = None          # mutável: não use Individual como chave de dict; use ``key()``
