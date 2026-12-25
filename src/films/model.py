"""The model: EASE (Steck, 2019, arxiv.org/abs/1905.03375) with two additions.

EASE learns one number per pair of films: how much liking the first one speaks for the second. The score of a film, for a
person, is the sum of these numbers over the films that person likes. The numbers are the solution of a least squares
problem, "find each like of a person from their other likes", so one matrix inversion gives the best ones: no training loop.

The two additions:
- `dropout`, from EDLAE (Steck, NeurIPS 2020): learn as if each like was erased with this probability. Films that many
  people like are held back more, so the model does not lean on a few very popular films;
- `beta`: a person with n likes weighs 1 / n^beta, so those who rate thousands of films do not decide for everyone.
"""

from typing import NamedTuple

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp


class Settings(NamedTuple):
    beta: float
    dropout: float
    penalty: float


# EASE alone, with the penalty that its article gives for MovieLens 20M.
EASE_OF_THE_ARTICLE = Settings(beta=0.0, dropout=0.0, penalty=500.0)


def common_likes(likes: sp.csr_matrix, beta: float = 0.0) -> np.ndarray:
    """G = X' · diag(1 / likes^beta) · X. Without weights, G[i, j] counts the people who like both films."""
    count = np.asarray(likes.sum(axis=1)).ravel()
    weighted = (sp.diags_array((count**-beta).astype(np.float32)) @ likes).tocsc()
    turned = likes.T.tocsr()
    G = np.empty((likes.shape[1],) * 2, dtype=np.float32)
    for start in range(0, len(G), 1000):  # by blocks: the sparse product would take more memory than the dense result
        G[:, start : start + 1000] = (turned @ weighted[:, start : start + 1000]).toarray()
    return G


def solve(G: np.ndarray, dropout: float, penalty: float) -> np.ndarray:
    """B, the weight of each film (row) for each other film (column).

    P = (G + diag(penalty + dropout / (1 - dropout) · diag(G)))⁻¹, then B = -P / diag(P) with zeros on the diagonal:
    a film must not be explained by itself.
    """
    P = G.copy()
    P[np.diag_indices_from(P)] += penalty + dropout / (1 - dropout) * np.diag(G)
    P = la.inv(P, overwrite_a=True, assume_a="pos", check_finite=False)
    # P is symmetric: turning it changes no value, it only makes each row contiguous, which the scores need to be fast.
    B = P.T if P.flags.f_contiguous else P
    B /= -np.diag(P).copy()
    np.fill_diagonal(B, 0)
    return B


def fit(likes: sp.csr_matrix, settings: Settings) -> np.ndarray:
    return solve(common_likes(likes, settings.beta), settings.dropout, settings.penalty)
