import numpy as np
import pandas as pd
import pytest

from films.data import keep_likes, split_people


@pytest.fixture(scope="session")
def ratings() -> pd.DataFrame:
    """400 made-up people and 60 films. Each person belongs to one of three groups, and prefers the films of that group."""
    random = np.random.default_rng(0)
    rows = []
    for person in range(1, 401):
        for film in random.choice(60, size=random.integers(8, 30), replace=False):
            stars = random.choice([4, 4.5, 5]) if film % 3 == person % 3 else random.choice([1, 2, 3, 3.5, 4])
            rows.append((person, film + 100, stars))
    return pd.DataFrame(rows, columns=["person", "film", "stars"]).sort_values(["person", "film"], ignore_index=True)


@pytest.fixture(scope="session")
def split(ratings):
    return split_people(keep_likes(ratings), held_out=50)
