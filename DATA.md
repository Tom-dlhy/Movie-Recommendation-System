# Data

The films, ratings and titles come from [MovieLens](https://grouplens.org/datasets/movielens/), by GroupLens, at the
University of Minnesota. This repository holds no MovieLens file: `films download` fetches them from GroupLens and checks
their MD5 sums.

| Dataset | Used for | May be shared again |
| --- | --- | --- |
| MovieLens 100K | Judging the first version of the project | No, not without permission |
| MovieLens 20M | Comparing the code with published results | No, not without permission |
| MovieLens 32M | The model of the demo | Yes, transformed or not, under the same conditions |

The conditions are in the README of each dataset ([100K](https://files.grouplens.org/datasets/movielens/ml-100k-README.txt),
[20M](https://files.grouplens.org/datasets/movielens/ml-20m-README.html),
[32M](https://files.grouplens.org/datasets/movielens/ml-32m-README.html)). For all three:

- no commercial or revenue-bearing use without permission from GroupLens;
- nothing may state or suggest that the University of Minnesota or GroupLens endorses the work;
- any publication cites the article below.

`build/films.json` is a transformed copy of MovieLens 32M: titles, number of likes, and a model learned from the ratings.
It is shared **under these same conditions**. Only measures are published for 100K and 20M.

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on
> Interactive Intelligent Systems (TiiS) 5, 4: 19:1–19:19. https://doi.org/10.1145/2827872
