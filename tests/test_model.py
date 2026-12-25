import numpy as np
import pytest

from films.model import Settings, common_likes, fit

ALL = [Settings(0, 0, 50), Settings(0.5, 0, 20), Settings(0, 1 / 3, 20), Settings(0.5, 1 / 3, 20)]


@pytest.mark.parametrize("settings", ALL)
def test_no_film_speaks_for_itself(split, settings):
    assert np.all(np.diag(fit(split.train, settings)) == 0)


@pytest.mark.parametrize("settings", ALL)
def test_same_result_as_a_direct_resolution(split, settings):
    """The formula solves all films at once. Here, each film is solved alone, by least squares on the other films."""
    X = split.train.toarray().astype(float)
    weight = X.sum(axis=1) ** -settings.beta
    G = X.T @ (weight[:, None] * X)
    ridge = settings.penalty + settings.dropout / (1 - settings.dropout) * np.diag(G)
    B = fit(split.train, settings)
    for film in range(X.shape[1]):
        others = np.delete(np.arange(X.shape[1]), film)
        # min |√w (x - X_others b)|² + Σ ridge b², written as one ordinary least squares problem.
        rows = np.vstack([np.sqrt(weight)[:, None] * X[:, others], np.diag(np.sqrt(ridge[others]))])
        aim = np.concatenate([np.sqrt(weight) * X[:, film], np.zeros(len(others))])
        direct = np.linalg.lstsq(rows, aim, rcond=None)[0]
        assert np.allclose(B[others, film], direct, atol=1e-5)


def test_common_likes_counts_people(split):
    X = split.train.toarray()
    assert np.array_equal(common_likes(split.train), X.T @ X)
