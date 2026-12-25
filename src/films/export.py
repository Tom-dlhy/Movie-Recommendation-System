"""The page: `films.json`, with the 1,000 most liked films, their map, and the weights of the model between them."""

import base64
import json
import re

import numpy as np
import scipy.sparse as sp
from sklearn.manifold import TSNE

SHOWN = 1000
BOX = (1000, 680)
SEED = 2  # of the map. Chosen by eye among a few draws, for groups that are easy to name. It changes no advice.
SMALLEST = 0.003  # smaller weights are left out: the file, once compressed, is 2.6 times lighter
ARTICLES = "The|A|An|Le|La|Les|Il|El|Das|Der|Die"


# --- Titles --------------------------------------------------------------------------------------------------------


def clean_title(title: str) -> tuple[str, int]:
    """'Postman, The (Postino, Il) (1994)' becomes 'The Postman', 1994."""
    name, year = re.fullmatch(r"(.*?)\s*\((\d{4})\)\s*", title).groups()
    while shorter := re.fullmatch(r"(.+?)\s*\([^()]*\)", name):  # other titles, in brackets
        name = shorter[1]
    if turned := re.fullmatch(rf"(.*), ({ARTICLES})", name):
        name = f"{turned[2]} {turned[1]}"
    return name, int(year)


# --- Map -----------------------------------------------------------------------------------------------------------


def shared_public(likes: sp.csr_matrix) -> np.ndarray:
    """For each pair of films, from 0 to 1: people who like both / √(people who like one × people who like the other)."""
    both = (likes.T @ likes).toarray().astype(float)
    count = np.diag(both)
    return both / np.sqrt(np.outer(count, count))


def draw_map(shared: np.ndarray) -> np.ndarray:
    """A t-SNE: films that please the same people are placed side by side.

    Only the neighbours mean something. The distance between two films that are far apart cannot be read.
    """
    distance = np.clip(1 - shared, 0, None)
    np.fill_diagonal(distance, 0)
    place = TSNE(metric="precomputed", init="random", perplexity=35, random_state=SEED).fit_transform(distance)
    # Halfway between the place and its rank: the films fill the box, and the groups can still be seen.
    ranks = place.argsort(axis=0).argsort(axis=0) / (len(place) - 1)
    place = (place - place.min(axis=0)) / np.ptp(place, axis=0)
    return push_apart((place + ranks) / 2 * BOX)


def neighbours_share(shared: np.ndarray, place: np.ndarray, closest: int = 5) -> tuple[float, float]:
    """The public shared by a film and its closest films on the map, and by two films of the map taken at random."""
    far = np.linalg.norm(place[:, None] - place, axis=2)
    np.fill_diagonal(far, np.inf)
    near = np.argsort(far, axis=1)[:, :closest]
    others = ~np.eye(len(shared), dtype=bool)
    return float(np.take_along_axis(shared, near, axis=1).mean()), float(shared[others].mean())


def push_apart(place: np.ndarray, room: float = 17, rounds: int = 300) -> np.ndarray:
    """Moves apart the films closer than `room`, so that each one can be clicked."""
    for _ in range(rounds):
        gap = place[:, None] - place
        far = np.linalg.norm(gap, axis=2)
        np.fill_diagonal(far, np.inf)
        push = np.clip(room - far, 0, None) / 4 / np.maximum(far, 0.01)
        place = np.clip(place + np.clip((gap * push[..., None]).sum(axis=1), -3, 3), 0, BOX)
    return place


# --- Weights -------------------------------------------------------------------------------------------------------


def without_small(weights: np.ndarray) -> np.ndarray:
    return np.where(np.abs(weights) < SMALLEST, 0, weights)


def pack(weights: np.ndarray) -> tuple[str, float]:
    """One signed byte per weight. Most weights are small: the square root keeps them precise."""
    largest = float(np.abs(weights).max())
    packed = np.round(np.sign(weights) * np.sqrt(np.abs(weights) / largest) * 127).astype(np.int8)
    return base64.b64encode(packed.tobytes()).decode(), largest


def unpack(text: str, largest: float) -> np.ndarray:
    """What the page does to read the weights."""
    value = np.frombuffer(base64.b64decode(text), dtype=np.int8) / 127
    return (np.sign(value) * value**2 * largest).reshape((int(np.sqrt(len(value))),) * 2)


def same_advice(full: np.ndarray, page: np.ndarray, shown: np.ndarray, count: np.ndarray, likes: int = 3, advised: int = 8) -> np.ndarray:
    """The page only knows 1,000 films, with rounded weights: the share of its advice that the full model gives too.

    Judged on 2,000 made-up visitors who like three films of the map, drawn according to how many people like them.
    """
    random = np.random.default_rng(0)
    shares = []
    for _ in range(2000):
        pick = random.choice(len(shown), likes, replace=False, p=count / count.sum())
        by_full, by_page = full[shown[pick]].sum(axis=0), page[pick].sum(axis=0)
        by_full[shown[pick]] = by_page[pick] = -np.inf
        best_full, best_page = np.argsort(-by_full)[:advised], shown[np.argsort(-by_page)[:advised]]
        shares.append(len(set(best_full) & set(best_page)) / advised)
    return np.array(shares)


# --- File ----------------------------------------------------------------------------------------------------------


def to_json(titles: list[str], place: np.ndarray, count: np.ndarray, weights: np.ndarray, measured: dict[str, float], catalogue: int) -> str:
    text, largest = pack(weights)
    films = [
        [*clean_title(title), int(x), int(y), int(people)]
        for title, (x, y), people in zip(titles, place.round(), count, strict=True)
    ]
    page = {"films": films, "measured": measured, "catalogue": catalogue, "largest": largest, "weights": text}
    return json.dumps(page, ensure_ascii=False, separators=(",", ":")) + "\n"
