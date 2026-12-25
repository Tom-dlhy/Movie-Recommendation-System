"""MovieLens: the download, the likes, and the split of people of Liang et al. (2018, arxiv.org/abs/1802.05814)."""

import hashlib
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

URL = "https://files.grouplens.org/datasets/movielens"
FOLDER = Path("data")
# The MD5 sums that GroupLens publishes next to each file.
MD5 = {
    "ml-100k": "0e33842e24a9c977be4e0107933c0723",
    "ml-20m": "cd245b17a1ae2cc31bb14903e1204af3",
    "ml-32m": "d472be332d4daa821edc399621853b57",
}

SEED = 98765  # the seed of Liang et al.: with it, the people held out are the same as in the papers
LIKED_FROM = 4.0  # stars
FEWEST_LIKES_PER_PERSON = 5
# Our own choice for 32M, to leave out films that almost nobody has seen. The papers keep every film of 20M.
FEWEST_LIKES_PER_FILM = {"ml-20m": 1, "ml-32m": 50}


# --- Files ---------------------------------------------------------------------------------------------------------


def archive(name: str) -> Path:
    return FOLDER / f"{name}.zip"


def download(name: str) -> None:
    """Downloads a dataset and checks its MD5 sum. Does nothing when the right file is already there."""
    target = archive(name)
    if target.exists() and _md5(target) == MD5[name]:
        print(f"{name}: already there, MD5 checked")
        return
    FOLDER.mkdir(exist_ok=True)
    partial = target.with_suffix(".partial")
    with urllib.request.urlopen(f"{URL}/{name}.zip") as answer, partial.open("wb") as file:
        shutil.copyfileobj(answer, file)
    if (found := _md5(partial)) != MD5[name]:
        raise ValueError(f"{name}: the MD5 sum is {found}, expected {MD5[name]}")
    partial.rename(target)
    print(f"{name}: downloaded, MD5 checked")


def _md5(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "md5").hexdigest()


def read_ratings(name: str) -> pd.DataFrame:
    """One row per rating: `person`, `film`, `stars`. Read straight from the archive."""
    names = ["person", "film", "stars"]
    with zipfile.ZipFile(archive(name)) as files:
        if name == "ml-100k":
            return pd.read_csv(files.open("ml-100k/u.data"), sep="\t", names=names, usecols=range(3))
        return pd.read_csv(files.open(f"{name}/ratings.csv"), header=0, names=names, usecols=range(3))


def read_titles(name: str) -> pd.Series:
    """The title of each film, with its year, by film number."""
    with zipfile.ZipFile(archive(name)) as files:
        films = pd.read_csv(files.open(f"{name}/movies.csv"), index_col="movieId")
    return films["title"]


# --- Protocol ------------------------------------------------------------------------------------------------------


@dataclass
class HeldOut:
    """People the model never sees. It is given some of the films they like, and has to find the hidden ones."""

    given: sp.csr_matrix
    hidden: sp.csr_matrix


@dataclass
class Split:
    """Every matrix has one row per person and one column per film: 1 for a like, 0 otherwise."""

    films: np.ndarray  # the MovieLens number of each column
    train: sp.csr_matrix
    validation: HeldOut
    test: HeldOut


def keep_likes(ratings: pd.DataFrame, fewest_per_film: int = 1) -> pd.DataFrame:
    """Ratings of 4 stars or more, for films with enough likes, then for people with enough likes."""
    likes = ratings.loc[ratings["stars"] >= LIKED_FROM, ["person", "film"]]
    likes = likes[likes.groupby("film")["film"].transform("size") >= fewest_per_film]
    return likes[likes.groupby("person")["person"].transform("size") >= FEWEST_LIKES_PER_PERSON]


def split_people(likes: pd.DataFrame, held_out: int = 10_000) -> Split:
    """Shuffles the people: the last ones are for the test, those just before for the validation, the others for training."""
    people = np.sort(likes["person"].unique())
    people = people[np.random.RandomState(SEED).permutation(len(people))]
    train, validation, test = np.split(people, [len(people) - 2 * held_out, len(people) - held_out])

    # The catalogue is what the training people like: a film that only the others like cannot be learned.
    known = likes[likes["person"].isin(train)]
    films = known["film"].unique()
    return Split(films, _matrix(known, train, films), _hold_out(likes, validation, films), _hold_out(likes, test, films))


def _hold_out(likes: pd.DataFrame, people: np.ndarray, films: np.ndarray) -> HeldOut:
    """Hides 20 % of the likes of each person. The draws are made in the same order as in the code of Liang et al."""
    likes = likes[likes["person"].isin(people) & likes["film"].isin(films)].sort_values("person", kind="stable")
    random = np.random.RandomState(SEED)
    hidden = np.zeros(len(likes), dtype=bool)
    start = 0
    for count in likes.groupby("person").size():
        if count >= FEWEST_LIKES_PER_PERSON:
            hidden[start + random.choice(count, size=int(0.2 * count), replace=False)] = True
        start += count
    return HeldOut(_matrix(likes[~hidden], people, films), _matrix(likes[hidden], people, films))


def _matrix(likes: pd.DataFrame, people: np.ndarray, films: np.ndarray) -> sp.csr_matrix:
    rows = pd.Index(people).get_indexer(likes["person"])
    columns = pd.Index(films).get_indexer(likes["film"])
    return sp.csr_matrix((np.ones(len(likes), dtype=np.float32), (rows, columns)), shape=(len(people), len(films)))


def load(name: str) -> Split:
    return split_people(keep_likes(read_ratings(name), FEWEST_LIKES_PER_FILM[name]))
