"""Judges the first version of this project (November 2024) again, on its advice and not only on its ratings.

    uv run python v1/rejudge.py

The notebook fills the missing ratings, keeps the first 12 components of an SVD, and advises the films with the best
predicted ratings. As in the notebook, a quarter of the ratings of MovieLens 100K is set aside at random. The notebook did
not fix the seed of this draw, so its exact figures cannot be found again: here, the draw is made 10 times.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.model_selection import train_test_split

from films.data import LIKED_FROM, read_ratings

COMPONENTS = 12  # the value kept by the notebook, which had compared 20 of them on the test ratings
DRAWS, ADVISED = 10, 20


def table(ratings: pd.DataFrame, people: np.ndarray, films: np.ndarray) -> np.ndarray:
    """One row per person, one column per film, NaN where there is no rating."""
    return ratings.pivot(index="person", columns="film", values="stars").reindex(index=people, columns=films).to_numpy()


def fill_with_neighbours(train: np.ndarray) -> np.ndarray:
    """The average of the 5 closest people who rated the film. As in the notebook, 0 for a film without any rating."""
    rated = ~np.isnan(train).all(axis=0)
    filled = np.zeros_like(train)
    filled[:, rated] = KNNImputer(n_neighbors=5).fit_transform(train[:, rated])
    return filled


def first_components(filled: np.ndarray) -> np.ndarray:
    U, S, V = np.linalg.svd(filled, full_matrices=False)
    return U[:, :COMPONENTS] * S[:COMPONENTS] @ V[:COMPONENTS]


def averages(train: np.ndarray) -> np.ndarray:
    """No model at all: the average of the film, moved by how generous the person is."""
    everyone = np.nanmean(train)
    count = (~np.isnan(train)).sum(axis=0)
    film = np.divide(np.nansum(train, axis=0), count, out=np.full(train.shape[1], everyone), where=count > 0)
    return film + np.nanmean(train - film, axis=1, keepdims=True)


def judge(seed: int) -> dict[str, dict[str, float]]:
    ratings = read_ratings("ml-100k")
    people, films = np.sort(ratings["person"].unique()), np.sort(ratings["film"].unique())
    train, test = (table(part, people, films) for part in train_test_split(ratings, test_size=0.25, random_state=seed))
    times_rated = (~np.isnan(train)).sum(axis=0)
    to_find = test >= LIKED_FROM
    judged = to_find.any(axis=1)

    def one(predicted: np.ndarray, gives_ratings: bool = True) -> dict[str, float]:
        scores = np.where(np.isnan(train), predicted, -np.inf)
        advice = np.argsort(-scores, axis=1, kind="stable")[:, :ADVISED]
        found = np.take_along_axis(to_find, advice, axis=1).sum(axis=1)
        return {
            "MAE": float(np.nanmean(np.abs(predicted - test))) if gives_ratings else np.nan,
            "Recall@20": float((found[judged] / np.minimum(to_find.sum(axis=1)[judged], ADVISED)).mean()),
            "rated 3 times or less": float((times_rated[advice] <= 3).mean()),
        }

    return {
        "KNN then SVD (kept in 2024)": one(first_components(fill_with_neighbours(train))),
        "Zeros then SVD (rejected in 2024)": one(first_components(np.nan_to_num(train))),
        "Film and person averages": one(averages(train)),
        "Most popular films": one(np.tile(times_rated.astype(float), (len(people), 1)), gives_ratings=False),
    }


def main() -> None:
    with ProcessPoolExecutor(5) as pool:
        draws = list(pool.map(judge, range(DRAWS)))
    result = {}
    print(f"{'':36}{'MAE':>16}{'Recall@20':>18}{'rated 3 times or less':>26}")
    for method in draws[0]:
        values = pd.DataFrame([draw[method] for draw in draws])
        mean, spread = values.mean(), values.std()
        known = [name for name in values if not np.isnan(mean[name])]
        result[method] = {name: [round(mean[name], 5), round(spread[name], 5)] for name in known}
        cells = ["-" if np.isnan(mean[name]) else f"{mean[name]:.3f} ± {spread[name]:.3f}" for name in values]
        print(f"{method:36}{cells[0]:>16}{cells[1]:>18}{cells[2]:>26}")
    print(f"Mean of {DRAWS} draws ± standard deviation between draws")
    Path("results/first-version.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
