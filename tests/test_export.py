import base64
import json

import numpy as np
import pytest

from films import export
from films.model import Settings, fit


@pytest.mark.parametrize(
    ("title", "clean"),
    [
        ("Toy Story (1995)", ("Toy Story", 1995)),
        ("Shawshank Redemption, The (1994)", ("The Shawshank Redemption", 1994)),
        ("Seven (a.k.a. Se7en) (1995)", ("Seven", 1995)),
        ("Postman, The (Postino, Il) (1994)", ("The Postman", 1994)),
        ("Good, the Bad and the Ugly, The (Buono, il brutto, il cattivo, Il) (1966)", ("The Good, the Bad and the Ugly", 1966)),
        ("Monsters, Inc. (2001)", ("Monsters, Inc.", 2001)),
        ("(500) Days of Summer (2009)", ("(500) Days of Summer", 2009)),
        ("2001: A Space Odyssey (1968) ", ("2001: A Space Odyssey", 1968)),
    ],
)
def test_titles(title, clean):
    assert export.clean_title(title) == clean


@pytest.fixture(scope="module")
def weights(split):
    return fit(split.train, Settings(0.5, 1 / 3, 20))


def test_the_file_is_read_back_as_it_was_written(split, weights):
    count = np.asarray(split.train.sum(axis=0)).ravel()
    place = np.random.default_rng(0).random((60, 2)) * export.BOX
    measured = {"popular": 0.1, "ease": 0.2, "model": 0.3}
    text = export.to_json([f"Film {i}, The (19{i + 10})" for i in range(60)], place, count, weights, measured, 60)
    page = json.loads(text)

    assert page["films"][3] == ["The Film 3", 1913, round(place[3, 0]), round(place[3, 1]), int(count[3])]
    assert page["measured"] == measured and page["catalogue"] == 60

    # The same steps as in the page: one signed byte per weight, row after row.
    raw = np.frombuffer(base64.b64decode(page["weights"]), dtype=np.int8).astype(float).reshape(60, 60) / 127
    read = np.sign(raw) * raw * raw * page["largest"]
    assert np.array_equal(read, export.unpack(page["weights"], page["largest"]))
    # Each weight is off by half a step at most, on a square root scale.
    assert np.abs(np.sqrt(np.abs(read)) - np.sqrt(np.abs(weights))).max() <= np.sqrt(page["largest"]) / 127 / 2 + 1e-6
    assert np.all((np.sign(read) == np.sign(weights)) | (read == 0))

    # Written again from what was read, the file does not change.
    assert export.pack(read) == (page["weights"], pytest.approx(page["largest"]))


def test_the_page_gives_the_advice_of_the_full_model(split, weights):
    everything = np.arange(60)
    count = np.asarray(split.train.sum(axis=0)).ravel()
    assert np.all(export.same_advice(weights, weights, everything, count) == 1)
    assert export.same_advice(weights, export.unpack(*export.pack(weights)), everything, count).mean() > 0.9


def test_shared_public(split):
    shared = export.shared_public(split.train)
    X = split.train.toarray()
    assert shared[0, 1] == pytest.approx((X[:, 0] * X[:, 1]).sum() / np.sqrt(X[:, 0].sum() * X[:, 1].sum()))
    assert np.allclose(np.diag(shared), 1)


def test_films_of_the_map_are_in_the_box_and_apart():
    place = export.push_apart(np.random.default_rng(0).random((300, 2)) * 200 + 300)
    far = np.linalg.norm(place[:, None] - place, axis=2) + 99 * np.eye(300)
    assert (place >= 0).all() and (place <= export.BOX).all()
    assert far.min() > 12
