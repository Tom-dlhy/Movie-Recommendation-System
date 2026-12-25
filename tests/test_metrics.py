import numpy as np
import pytest
import scipy.sparse as sp

from films import metrics
from films.model import Settings, fit


def test_measures_by_hand():
    # One person, 3 hidden films, found at ranks 1 and 4. Another, 1 hidden film, never found.
    found = np.zeros((2, 100))
    found[0, [0, 3]] = 1
    count = np.array([3, 1])
    assert metrics.recall(found, count, 20) == pytest.approx([2 / 3, 0])
    assert metrics.recall(found, count, 2) == pytest.approx([1 / 2, 0])  # divided by min(2, 3)
    best = 1 + 1 / np.log2(3) + 1 / np.log2(4)
    assert metrics.ndcg(found, count, 100) == pytest.approx([(1 + 1 / np.log2(5)) / best, 0])


def test_mean_and_standard_error():
    advice = np.tile(np.arange(100), (3, 1))
    hidden = sp.csr_matrix(([1, 1], ([0, 1], [0, 150])), shape=(3, 200))  # the third person has nothing hidden
    mean = metrics.Mean.of(metrics.measure(advice, hidden)["Recall@20"])
    assert mean.value == pytest.approx(0.5)
    assert mean.error == pytest.approx(np.std([1, 0], ddof=1) / np.sqrt(2), abs=1e-5)


def test_a_film_already_liked_is_never_advised(split):
    given = split.test.given
    for score in (metrics.popularity(split.train), metrics.weights(fit(split.train, Settings(0.5, 1 / 3, 20)))):
        advice = metrics.advise(score, given, depth=10)
        for person, films in enumerate(advice):
            assert not set(films) & set(given[person].indices)
            assert len(set(films)) == 10


def test_advice_goes_from_the_best_score_to_the_worst(split):
    score = metrics.weights(fit(split.train, Settings(0, 0, 50)))
    scores = score(split.test.given)
    scores[split.test.given.nonzero()] = -np.inf
    assert np.array_equal(metrics.advise(score, split.test.given, depth=10), np.argsort(-scores, axis=1)[:, :10])
