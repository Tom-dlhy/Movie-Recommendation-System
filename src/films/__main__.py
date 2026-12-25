"""One command per step: `films download`, `films check`... and `films all` for everything."""

import argparse
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from films import data, export, metrics, report
from films.metrics import Mean
from films.model import EASE_OF_THE_ARTICLE, Settings, common_likes, fit, solve

RESULTS, BUILD = Path("results"), Path("build")

# Table 1 of the EASE article, on MovieLens 20M.
ARTICLE = {"Recall@20": 0.391, "Recall@50": 0.521, "NDCG@100": 0.420}
TOLERANCE = 0.003

BETAS = [0.0, 0.25, 0.5, 0.7]
DROPOUTS = [0.0, 0.2, 1 / 3, 0.45]
PENALTIES = [10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0]


def download() -> None:
    """Downloads the three datasets and checks their MD5 sums."""
    for name in data.MD5:
        data.download(name)


def check() -> None:
    """Checks the protocol: EASE on MovieLens 20M must give the values of its article."""
    split = data.load("ml-20m")
    people = split.train.shape[0] + split.validation.given.shape[0] + split.test.given.shape[0]
    print(f"{people:,} people and {len(split.films):,} films (expected: 136,677 and 20,108)")
    result = metrics.judge(metrics.weights(fit(split.train, EASE_OF_THE_ARTICLE)), split.test)
    for name, expected in ARTICLE.items():
        print(f"{name:10} {result[name]}   article: {expected:.3f}")
    same_data = (people, len(split.films)) == (136_677, 20_108)
    if not same_data or any(abs(result[name].value - expected) > TOLERANCE for name, expected in ARTICLE.items()):
        raise SystemExit("The protocol is wrong somewhere: EASE does not give the values of its article.")


def first_version() -> None:
    """Judges the first version of the project (2024) on its advice."""
    subprocess.run([sys.executable, "v1/rejudge.py"], check=True)


def tune(name: str) -> None:
    """Tries every setting of the grid on the validation people, and keeps the whole table."""
    split = data.load(name)
    rows = []
    for beta in BETAS:
        G = common_likes(split.train, beta)
        for dropout, penalty in itertools.product(DROPOUTS, PENALTIES):
            result = metrics.judge(metrics.weights(solve(G, dropout, penalty)), split.validation)
            row = {"beta": beta, "dropout": round(dropout, 4), "penalty": penalty}
            for measure, mean in result.items():
                row |= {measure: mean.value, f"{measure} error": mean.error}
            rows.append(row)
            print(*row.values(), flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / f"tune-{name}.csv", index=False)


def chosen() -> tuple[Settings, Settings]:
    """The settings of EASE alone (only its penalty is free) and of the model: the best NDCG@100 on the validation people.

    Many settings are too close to tell apart, so we keep the same one for both datasets: the best on average.
    """
    grids = [report.read_grid(RESULTS, name)["NDCG@100"] for name in data.FEWEST_LIKES_PER_FILM]
    average = sum(grids) / len(grids)
    return Settings(0.0, 0.0, average.loc[0.0, 0.0].idxmax()), Settings(*average.idxmax())


def test() -> None:
    """The final measures, on the test people, with the settings chosen on the validation people."""
    ease, model = chosen()
    result = {"settings": {"ease": ease._asdict(), "model": model._asdict()}}
    for name, fewest_likes in data.FEWEST_LIKES_PER_FILM.items():
        result[name] = _compare(data.load(name), fewest_likes, {"popular": None, "ease": ease, "model": model})
        print(name, json.dumps(result[name], indent=2), flush=True)
    _write(RESULTS / "test.json", result)


def _compare(split: data.Split, fewest_likes: int, settings: dict[str, Settings | None]) -> dict:
    count, known = _most_liked(split)
    methods, per_person = {}, {}
    for method, values in settings.items():
        score = metrics.weights(fit(split.train, values)) if values else metrics.popularity(split.train)
        advice = metrics.advise(score, split.test.given)
        per_person[method] = metrics.measure(advice, split.test.hidden)
        first = advice[:, :20]
        methods[method] = {measure: Mean.of(each) for measure, each in per_person[method].items()} | {
            "catalogue advised": round(len(np.unique(first)) / len(split.films), 4),
            "advice among the 1,000 most liked": _share(np.isin(first, known)),
        }
    # Both methods judge the same people, so the error of the difference is much smaller than that of each mean.
    ease, model = per_person["ease"], per_person["model"]
    hidden = split.test.hidden.indices
    return {
        "training people": split.train.shape[0],
        "people judged": len(model["Recall@20"]),
        "films": len(split.films),
        "methods": methods,
        "gain over ease": {measure: Mean.of(model[measure] - ease[measure]) for measure in model},
        "hidden films among the 1,000 most liked": _share(np.isin(hidden, known)),
        # The rule "at least 50 likes" counts everyone, test people included. These films owe their place to it.
        "films under the limit without the held-out people": int((count < fewest_likes).sum()),
        "their share of the hidden films": _share(count[hidden] < fewest_likes),
    }


def page() -> None:
    """Writes build/films.json, the file read by the demo of the portfolio."""
    split, titles = data.load("ml-32m"), data.read_titles("ml-32m")
    count, shown = _most_liked(split)
    B = fit(split.train, chosen()[1])
    weights = export.without_small(B[np.ix_(shown, shown)])
    shared = export.shared_public(split.train[:, shown])
    place = export.draw_map(shared)
    methods = json.loads((RESULTS / "test.json").read_text())["ml-32m"]["methods"]
    content = {
        "films": export.describe(titles[split.films[shown]], place, count[shown]),
        "measured": {method: round(values["Recall@20"][0], 4) for method, values in methods.items()},
        "catalogue": len(split.films),
        **export.pack(weights),
    }
    _write(BUILD / "films.json", content, compact=True)

    near, random = export.neighbours_share(shared, place)
    same = export.same_advice(B, export.unpack(**export.pack(weights)), shown, count[shown])
    facts = {
        "advice identical to the full model": Mean.of(same),
        "public shared by neighbours": round(near, 3),
        "public shared by two films at random": round(random, 3),
    }
    print(json.dumps(facts, indent=2))
    _write(RESULTS / "page.json", facts)


def tables() -> None:
    """Prints the tables of the README from the files of results/."""
    print(report.all_tables(RESULTS))


def everything() -> None:
    """Runs every step, in order."""
    download()
    check()
    first_version()
    for name in data.FEWEST_LIKES_PER_FILM:
        tune(name)
    test()
    page()
    tables()


def _most_liked(split: data.Split) -> tuple[np.ndarray, np.ndarray]:
    """How many training people like each film, and the films of the page: the most liked ones, best first."""
    count = np.asarray(split.train.sum(axis=0)).ravel().astype(int)
    return count, np.argsort(-count, kind="stable")[: export.SHOWN]


def _share(yes: np.ndarray) -> float:
    return round(float(yes.mean()), 4)


def _write(path: Path, content: dict, compact: bool = False) -> None:
    path.parent.mkdir(exist_ok=True)
    layout = {"separators": (",", ":")} if compact else {"indent": 2}
    path.write_text(json.dumps(content, ensure_ascii=False, **layout) + "\n")
    print(f"{path}: {path.stat().st_size // 1024} KB")


COMMANDS = {
    "download": download,
    "check": check,
    "first-version": first_version,
    "tune": tune,
    "test": test,
    "page": page,
    "tables": tables,
    "all": everything,
}


def main() -> None:
    parser = argparse.ArgumentParser(prog="films", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, step in COMMANDS.items():
        command = commands.add_parser(name, help=step.__doc__)
        if step is tune:
            command.add_argument("name", choices=data.FEWEST_LIKES_PER_FILM)
    options = vars(parser.parse_args())
    start = time.time()
    COMMANDS[options.pop("command")](**options)
    print(f"Done in {time.time() - start:.0f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
