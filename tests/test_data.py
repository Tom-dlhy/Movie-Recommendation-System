import hashlib
import io

import numpy as np
import pandas as pd
import pytest

from films import data


def people_of(likes, split, matrix):
    """Finds who is behind each row of a matrix, from the films they like."""
    films_of = likes.groupby("person")["film"].agg(frozenset)
    owner = {films: person for person, films in films_of.items()}
    assert len(owner) == len(films_of), "two people like exactly the same films: the test cannot tell them apart"
    return {owner[frozenset(split.films[row.indices])] for row in matrix}


def test_a_like_starts_at_four_stars():
    ratings = pd.DataFrame({"person": 1, "film": range(8), "stars": [5, 4.5, 4, 4, 4, 3.5, 3, 0.5]})
    assert list(data.keep_likes(ratings)["film"]) == [0, 1, 2, 3, 4]


def test_rare_films_go_first_then_people_with_few_likes():
    liked = {1: [0, 1, 2, 3, 4], 2: [0, 1, 2, 3, 4], 3: [0, 1, 2, 3, 9]}
    rows = [(person, film, 5) for person, films in liked.items() for film in films]
    ratings = pd.DataFrame(rows, columns=["person", "film", "stars"])
    # Film 9 has one like: without it, person 3 only has four.
    assert set(data.keep_likes(ratings, fewest_per_film=2)["person"]) == {1, 2}


def test_nobody_is_in_two_groups(ratings, split):
    likes = data.keep_likes(ratings)
    train = people_of(likes, split, split.train)
    validation = people_of(likes, split, split.validation.given + split.validation.hidden)
    test = people_of(likes, split, split.test.given + split.test.hidden)
    assert (len(validation), len(test)) == (50, 50)
    assert not train & validation and not train & test and not validation & test
    assert train | validation | test == set(likes["person"])


def test_a_fifth_of_the_likes_is_hidden(split):
    for people in (split.validation, split.test):
        given, hidden = np.diff(people.given.indptr), np.diff(people.hidden.indptr)
        assert np.array_equal(hidden, (0.2 * (given + hidden)).astype(int))
        assert people.given.multiply(people.hidden).nnz == 0


def test_a_wrong_file_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "FOLDER", tmp_path)
    monkeypatch.setattr(data.urllib.request, "urlopen", lambda url: io.BytesIO(b"not the dataset"))
    with pytest.raises(ValueError, match="MD5"):
        data.download("ml-100k")
    assert not data.archive("ml-100k").exists()

    monkeypatch.setitem(data.MD5, "ml-100k", hashlib.md5(b"not the dataset").hexdigest())
    data.download("ml-100k")
    assert data.archive("ml-100k").read_bytes() == b"not the dataset"
