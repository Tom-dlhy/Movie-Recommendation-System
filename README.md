# Film recommendation

Tell it a few films you like, and it suggests others. For each suggestion, it can say which of your films it comes from.

The model learns from the likes of 178,933 people on [MovieLens](https://grouplens.org/datasets/movielens/). It is one
formula, solved by one matrix inversion: no neural network and no training loop.

## The first version chose the wrong measure

The first version (November 2024, in [`v1/`](v1/)) filled in the missing ratings, applied an SVD, and kept the method with
the smallest rating error. But nobody asks a recommender for a rating: they ask for a film to watch. Judged again on its
advice, by hiding ratings and looking for the liked films in its first 20 suggestions, the ranking is reversed:

| Method | Rating error (MAE) | Hidden films found in the first 20 |
| --- | --- | --- |
| KNN then SVD (kept in 2024) | 0.753 | 2.9% |
| Zeros then SVD (rejected in 2024) | 2.414 | 43.8% |
| Film and person averages | 0.748 | 1.1% |
| Most popular films | – | 22.5% |

The method kept in 2024 is the second worst here, and the one it rejected is the best. The reason is simple: 73% of the
films it advised had been rated three times or less. A film rated 5 by two people gets a very high predicted rating, and
goes straight to the top. Even its rating error is slightly worse than that of plain averages, without any model.

Two other mistakes, fixed in this version: the number of components had been chosen on the test ratings, and the
"SuperCharged KNN" never used the features of the users, although the README said so. The error that README called MSE was
not computed by the notebook, which printed a root mean squared error under that name.

## The model

A like is a rating of 4 stars or more. `X` holds one row per person and one column per film.

```
G = Xᵀ · diag(1 / likes^β) · X              who likes both films, for each pair
P = (G + diag(λ + p / (1 − p) · diag(G)))⁻¹
B = −P / diag(P), with zeros on the diagonal
score of every film for a person = x · B
```

`B[i, j]` says how much liking film `i` speaks for film `j`. A score is a sum over the films a person likes, so each
suggestion can be explained by the largest terms of the sum. This is EASE (Steck, 2019), with two additions:

- **`p`, the dropout of EDLAE** (Steck, 2020): learn as if each like was erased with probability `p`. The films that many
  people like are held back more, so that they do not explain everything.
- **`β`, a weight per person**: someone with `n` likes weighs `1 / n^β`. People who rate thousands of films do not decide
  for everyone.

The settings come from a grid of 112, measured on people used neither for training nor for the test. Many of them are too
close to tell apart, so both datasets use the same one, the best on average: β = 0.7, p = 1/3 and λ = 10.
For EASE alone, the best penalty is λ = 500, as in its article.

| MovieLens | NDCG@100 of the settings kept | Best of the grid | Settings within one standard error of the best |
| --- | --- | --- | --- |
| 20M | 0.4347 | 0.4347 | 20 of 112 |
| 32M | 0.4506 | 0.4507 | 22 of 112 |

The full tables are in [`results/`](results/).

## Results

The protocol is that of Liang et al. (2018), used by the papers cited below. 10,000 people are set aside, and the model never
sees them. 20% of the films they like are hidden. The model receives the others, ranks the whole catalogue, and we look at
where the hidden films come out. The settings above were chosen without them:
before the final test, they only served to check EASE against its article.

| MovieLens | Method | Recall@20 | Recall@50 | NDCG@100 |
| --- | --- | --- | --- | --- |
| 20M | Most popular films | 0.162 ± 0.002 | 0.235 ± 0.002 | 0.191 ± 0.002 |
| 20M | EASE | 0.391 ± 0.003 | 0.521 ± 0.003 | 0.420 ± 0.002 |
| 20M | This model | 0.396 ± 0.003 | 0.528 ± 0.003 | 0.427 ± 0.002 |
| 32M | Most popular films | 0.161 ± 0.002 | 0.235 ± 0.002 | 0.194 ± 0.002 |
| 32M | EASE | 0.399 ± 0.003 | 0.525 ± 0.003 | 0.441 ± 0.002 |
| 32M | This model | 0.404 ± 0.003 | 0.530 ± 0.003 | 0.447 ± 0.002 |

± is the standard error. The gain over EASE is small but clear, because both judge the same people: +0.0067 ± 0.0006 of
NDCG@100 on 20M, and +0.0056 ± 0.0005 on 32M.

**Against published results.** On MovieLens 20M, EASE gives here the same values as in its article (0.391, 0.521 and 0.420):
the protocol is the same. For NDCG@100, the papers report 0.426 for Mult-VAE, 0.442 for RecVAE and 0.450 for H+Vamp with
ImplicitSLIM, a neural network and the best published score I found (December 2026). This model reaches 95% of it.

## Limits

- **It favours well-known films.** The 1,000 most liked films receive 96% of its advice, but hold only 69% of the films people
  really liked. Over 10,000 people, only 26% of the catalogue is advised at least once.
- **It ignores time.** The hidden films are drawn at random, so the model may learn from films released after the ones it has to
  guess ([Ji et al.](https://arxiv.org/abs/2010.11060)). In real use, its results would probably be lower.
- **MovieLens influences its own data.** People rate, in part, what the site suggested to them
  ([Fan et al.](https://arxiv.org/abs/2307.09985)). A good score on MovieLens does not promise a good score elsewhere.
- **It cannot advise a new film.** Without any like, a film has no weight.
- **The catalogue of 32M was chosen with everyone.** It keeps the films with at least 50 likes, and the people set aside count in
  these 50. Without them, 404 films would be missing. They hold 0.2% of the hidden films, so the measures barely change.

| Method | Films advised to at least one person | Advice among the 1,000 most liked films |
| --- | --- | --- |
| Most popular films | 0.8% | 100.0% |
| EASE | 26.8% | 94.9% |
| This model | 26.0% | 95.6% |

## The demo page

`films page` writes `build/films.json`, read by the demo of my portfolio: the 1,000 most liked films, their place on a map, and the
weights between them. The advice is computed in the browser. The page knows fewer films than the full model, and its weights
are rounded to one byte: on average, 94% of its first 8 suggestions are also those of the full model.

The map is a t-SNE. The public that a film shares with its five closest neighbours is 2.6 times that of two films taken at
random. Only the neighbours mean something: the distance between two groups that are far apart cannot be read.

## Run it

You need [uv](https://docs.astral.sh/uv/), 16 GB of memory for MovieLens 20M, and 450 MB of disk space.

```sh
uv sync
uv run films all        # everything below, in order: about 40 minutes on a MacBook with an M5 chip
```

| Command | What it does |
| --- | --- |
| `uv run films download` | Downloads MovieLens 100K, 20M and 32M, and checks their MD5 sums |
| `uv run films check` | Checks that EASE gives the values of its article |
| `uv run films first-version` | Judges the first version again |
| `uv run films tune ml-32m` | Tries the 112 settings on the validation people (also `ml-20m`) |
| `uv run films test` | Measures the three methods on the test people |
| `uv run films page` | Writes `build/films.json` |
| `uv run films tables` | Prints the tables of this README |
| `uv run pytest` | Runs the tests: a few seconds, nothing to download |

The code is in [`src/films/`](src/films/): `data` (download and protocol), `model`, `metrics`, `export` (the page) and `report` (the tables).

## Data and sources

The data comes from MovieLens, by GroupLens. No commercial use, and GroupLens does not endorse this work: see [DATA.md](DATA.md).

- F. Maxwell Harper and Joseph A. Konstan, 2015, [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872)
- Harald Steck, 2019, [Embarrassingly Shallow Autoencoders for Sparse Data](https://arxiv.org/abs/1905.03375) (EASE)
- Harald Steck, 2020, [Autoencoders that don't overfit towards the Identity](https://proceedings.neurips.cc/paper/2020/hash/e33d974aae13e4d877477d51d8bafdc4-Abstract.html) (EDLAE)
- Dawen Liang et al., 2018, [Variational Autoencoders for Collaborative Filtering](https://arxiv.org/abs/1802.05814) (Mult-VAE and the protocol)
- Ilya Shenbin et al., 2019, [RecVAE](https://arxiv.org/abs/1912.11160)
- Ilya Shenbin and Sergey Nikolenko, 2024, [ImplicitSLIM and How it Improves Embedding-based Collaborative Filtering](https://arxiv.org/abs/2406.00198)
