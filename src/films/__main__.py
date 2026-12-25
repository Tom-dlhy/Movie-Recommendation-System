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


def chosen(name: str) -> tuple[Settings, Settings]:
    """The best settings on the validation people: for EASE alone (only its penalty is free), and for the model."""
    grid = pd.read_csv(RESULTS / f"tune-{name}.csv").sort_values("NDCG@100", ascending=False)
    alone = grid[(grid["beta"] == 0) & (grid["dropout"] == 0)]
    return tuple(Settings(*map(float, rows.iloc[0][["beta", "dropout", "penalty"]])) for rows in (alone, grid))


def test() -> None:
    """The final measures, on the test people, with the settings chosen on the validation people."""
    result = {}
    for name in data.FEWEST_LIKES_PER_FILM:
        split = data.load(name)
        ease, model = chosen(name)
        count = np.asarray(split.train.sum(axis=0)).ravel()
        known = np.argsort(-count, kind="stable")[: export.SHOWN]
        hidden = split.test.hidden.indices
        methods, per_person = {}, {}
        for method, settings in (("popular", None), ("ease", ease), ("model", model)):
            score = metrics.weights(fit(split.train, settings)) if settings else metrics.popularity(split.train)
            advice = metrics.advise(score, split.test.given)
            per_person[method] = metrics.measure(advice, split.test.hidden)
            first = advice[:, :20]
            methods[method] = {measure: Mean.of(values) for measure, values in per_person[method].items()} | {
                "catalogue advised": round(len(np.unique(first)) / len(split.films), 4),
                "advice among the 1,000 most liked": round(float(np.isin(first, known).mean()), 4),
            }
            print(name, method, settings or "", methods[method], flush=True)
        result[name] = {
            "people judged": len(per_person["model"]["Recall@20"]),
            "training people": split.train.shape[0],
            "films": len(split.films),
            "settings": {"ease": ease._asdict(), "model": model._asdict()},
            "methods": methods,
            # Both methods judge the same people: the error of the difference is much smaller than that of each mean.
            "gain over ease": {
                measure: Mean.of(values - per_person["ease"][measure]) for measure, values in per_person["model"].items()
            },
            "hidden films among the 1,000 most liked": round(float(np.isin(hidden, known).mean()), 4),
            # The rule "at least 50 likes" counts everyone, test people included. These films owe their place to it.
            "films under the limit without the held-out people": int((count < data.FEWEST_LIKES_PER_FILM[name]).sum()),
            "their share of the hidden films": round(float((count[hidden] < data.FEWEST_LIKES_PER_FILM[name]).mean()), 5),
        }
    _write(RESULTS / "test.json", json.dumps(result, indent=2) + "\n")


def page() -> None:
    """Writes build/films.json, the file read by the demo of the portfolio."""
    split, titles = data.load("ml-32m"), data.read_titles("ml-32m")
    B = fit(split.train, chosen("ml-32m")[1])
    count = np.asarray(split.train.sum(axis=0)).ravel().astype(int)
    shown = np.argsort(-count, kind="stable")[: export.SHOWN]
    shared = export.shared_public(split.train[:, shown])
    place = export.draw_map(shared)
    methods = json.loads((RESULTS / "test.json").read_text())["ml-32m"]["methods"]
    measured = {method: round(values["Recall@20"][0], 4) for method, values in methods.items()}
    weights = export.without_small(B[np.ix_(shown, shown)])
    _write(BUILD / "films.json", export.to_json(list(titles[split.films[shown]]), place, count[shown], weights, measured, len(split.films)))

    near, random = export.neighbours_share(shared, place)
    same = Mean.of(export.same_advice(B, export.unpack(*export.pack(weights)), shown, count[shown]))
    facts = {"advice identical to the full model": same, "public shared by neighbours": round(near, 3), "public shared by two films at random": round(random, 3)}
    print(facts)
    _write(RESULTS / "page.json", json.dumps(facts, indent=2) + "\n")


def tables() -> None:
    """Prints the tables of the README from the files of results/."""
    print(report.all_tables(RESULTS))


def everything() -> None:
    """Runs every step, in order."""
    for step in (download, check, first_version, *(lambda name=name: tune(name) for name in data.FEWEST_LIKES_PER_FILM), test, page, tables):
        step()


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_text(text)
    print(f"{path}: {len(text.encode()) // 1024} KB")


def main() -> None:
    parser = argparse.ArgumentParser(prog="films", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, step in {
        "download": download, "check": check, "first-version": first_version, "tune": tune, "test": test, "page": page, "tables": tables, "all": everything,
    }.items():
        command = commands.add_parser(name, help=step.__doc__)
        if step is tune:
            command.add_argument("name", choices=data.FEWEST_LIKES_PER_FILM)
        command.set_defaults(step=step)
    options = vars(parser.parse_args())
    del options["command"]
    step, start = options.pop("step"), time.time()
    step(**options)
    print(f"Done in {time.time() - start:.0f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
