"""The tables of the README, written from the files of results/. A test checks that the README holds the same ones."""

import json
from pathlib import Path

import pandas as pd

NAMES = {"popular": "Most popular films", "ease": "EASE", "model": "This model"}
DATASETS = {"ml-20m": "20M", "ml-32m": "32M"}
MEASURES = ["Recall@20", "Recall@50", "NDCG@100"]


def read_grid(results: Path, name: str) -> pd.DataFrame:
    """The table written by `films tune`: one row per setting."""
    return pd.read_csv(results / f"tune-{name}.csv", index_col=["beta", "dropout", "penalty"])


def markdown(head: list[str], rows: list[list[str]]) -> str:
    return "\n".join("| " + " | ".join(row) + " |" for row in [head, ["---"] * len(head), *rows])


def first_version(results: Path) -> str:
    methods = json.loads((results / "first-version.json").read_text())
    rows = [
        [name, "–" if values["MAE"] is None else f"{values['MAE'][0]:.3f}", f"{values['Recall@20'][0]:.1%}"]
        for name, values in methods.items()
    ]
    return markdown(["Method", "Rating error (MAE)", "Hidden films found in the first 20"], rows)


def test(results: Path) -> str:
    rows = [
        [label, NAMES[method], *(f"{values[measure][0]:.3f} ± {values[measure][1]:.3f}" for measure in MEASURES)]
        for name, label in DATASETS.items()
        for method, values in json.loads((results / "test.json").read_text())[name]["methods"].items()
    ]
    return markdown(["MovieLens", "Method", *MEASURES], rows)


def variety(results: Path) -> str:
    methods = json.loads((results / "test.json").read_text())["ml-32m"]["methods"]
    rows = [
        [NAMES[method], f"{values['catalogue advised']:.1%}", f"{values['advice among the 1,000 most liked']:.1%}"]
        for method, values in methods.items()
    ]
    return markdown(["Method", "Films advised to at least one person", "Advice among the 1,000 most liked films"], rows)


def settings(results: Path) -> str:
    """The settings kept for both datasets, and how many others are as good: within one standard error of the best one."""
    kept = json.loads((results / "test.json").read_text())["settings"]["model"]
    rows = []
    for name, label in DATASETS.items():
        grid = read_grid(results, name)
        best = grid.loc[grid["NDCG@100"].idxmax()]
        close = (grid["NDCG@100"] >= best["NDCG@100"] - best["NDCG@100 error"]).sum()
        ours = grid.loc[tuple(kept.values()), "NDCG@100"]
        rows.append([label, f"{ours:.4f}", f"{best['NDCG@100']:.4f}", f"{close} of {len(grid)}"])
    head = ["MovieLens", "NDCG@100 of the settings kept", "Best of the grid", "Settings within one standard error of the best"]
    return markdown(head, rows)


def all_tables(results: Path) -> str:
    return "\n\n".join(table(results) for table in (first_version, settings, test, variety))
