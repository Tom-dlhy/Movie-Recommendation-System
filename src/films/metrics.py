"""How good the advice is: the share of hidden films that come back in the first ones, and how high they come."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np
import scipy.sparse as sp

from films.data import HeldOut

DEPTH = 100
Score = Callable[[sp.csr_matrix], np.ndarray]  # from the likes of some people to the score of every film


class Mean(NamedTuple):
    value: float
    error: float  # standard error: another draw of people would move the value by about this much

    @classmethod
    def of(cls, values: np.ndarray) -> "Mean":
        return cls(round(float(values.mean()), 5), round(float(values.std(ddof=1) / np.sqrt(len(values))), 5))

    def __str__(self) -> str:
        return f"{self.value:.4f} ± {self.error:.4f}"


def popularity(likes: sp.csr_matrix) -> Score:
    """The simplest advice: the most liked films, the same for everyone."""
    count = np.asarray(likes.sum(axis=0)).ravel()
    return lambda given: np.tile(count, (given.shape[0], 1))


def weights(B: np.ndarray) -> Score:
    return lambda given: given @ B


def advise(score: Score, given: sp.csr_matrix, depth: int = DEPTH) -> np.ndarray:
    """The best films for each person, best first, without the films they were known to like."""

    def some(start: int) -> np.ndarray:
        rows = given[start : start + 500]
        scores = score(rows)
        scores[rows.nonzero()] = -np.inf
        best = np.argpartition(-scores, depth, axis=1)[:, :depth]
        order = np.argsort(-np.take_along_axis(scores, best, axis=1), axis=1)
        return np.take_along_axis(best, order, axis=1)

    with ThreadPoolExecutor(4) as pool:
        return np.concatenate(list(pool.map(some, range(0, given.shape[0], 500))))


def measure(advice: np.ndarray, hidden: sp.csr_matrix) -> dict[str, np.ndarray]:
    """The three measures of Liang et al., for each person who has at least one hidden film."""
    count = np.diff(hidden.indptr)
    judged = np.flatnonzero(count)
    count = count[judged]
    found = hidden[judged[:, None], advice[judged]].toarray()
    return {
        "Recall@20": recall(found, count, 20),
        "Recall@50": recall(found, count, 50),
        "NDCG@100": ndcg(found, count, 100),
    }


def recall(found: np.ndarray, count: np.ndarray, k: int) -> np.ndarray:
    """`found[p, r]` is 1 when the film at rank r is a hidden film of person p, who has `count[p]` of them."""
    return found[:, :k].sum(axis=1) / np.minimum(count, k)


def ndcg(found: np.ndarray, count: np.ndarray, k: int) -> np.ndarray:
    """A film found at rank r (from 1) earns 1 / log2(r + 1). The sum is divided by the best possible one."""
    gain = 1 / np.log2(np.arange(2, k + 2))
    return found[:, :k] @ gain / np.cumsum(gain)[np.minimum(count, k) - 1]


def judge(score: Score, people: HeldOut) -> dict[str, Mean]:
    return {name: Mean.of(values) for name, values in measure(advise(score, people.given), people.hidden).items()}
