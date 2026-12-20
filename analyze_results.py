"""Evaluate DFAOD scores in dataset row order and compare them to the paper."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from model import DEFAULT_CONTAMINATION

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RUNS = ROOT / "results" / "runs"
METRICS = ("AUC", "AP", "F1")


def printed_value(value):
    """Apply the four-decimal export and subsequent three-decimal typesetting."""
    exported = float(f"{value:.4f}")
    return float(f"{exported:.3f}")


def predict(scores):
    """Stable ties at the threshold favor the larger original row index."""
    scores = np.asarray(scores).reshape(-1)
    if not scores.size or not np.isfinite(scores).all():
        raise ValueError("Expected a nonempty vector of finite scores")
    count = max(1, int(np.ceil(DEFAULT_CONTAMINATION * scores.size)))
    labels = np.zeros(scores.size, dtype=int)
    labels[np.argsort(scores, kind="mergesort")[-count:]] = 1
    return labels


def evaluate(labels, scores):
    scores = np.asarray(scores).reshape(-1)
    predicted = predict(scores)
    return dict(AUC=roc_auc_score(labels, scores),
                AP=average_precision_score(labels, scores),
                F1=f1_score(labels, predicted, zero_division=0))


def published_results():
    tables = {}
    for key in METRICS:
        table = pd.read_csv(ROOT / "results" / "main" / f"{key}.csv", index_col="Dataset")
        tables[key] = table["DFAOD"]
    return pd.DataFrame(tables)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true",
                        help="Evaluate saved default runs against the manuscript")
    args = parser.parse_args()
    paper = published_results()
    if not args.compare:
        print(paper.to_string())
        return
    files = sorted(RUNS.glob("*.csv"))
    if not files:
        parser.error("Run run_unified_benchmark.py first.")
    manifest = pd.read_csv(DATA / "datasets.csv").set_index("Datasets")
    rows = {}
    for path in files:
        abbr = manifest.at[path.stem, "Abbr."]
        labels = pd.read_csv(DATA / path.name).values[:, -1]
        scores = pd.read_csv(path, float_precision="round_trip")["score"].to_numpy()
        rows[abbr] = evaluate(labels, scores)
    computed = pd.DataFrame.from_dict(rows, orient="index")
    print(computed.round(6).to_string())
    print("Mean over saved runs", computed.mean().round(6).to_dict())
    shown = computed.apply(lambda column: column.map(printed_value))
    diff = shown != paper.loc[shown.index]
    print("Differences from printed cells", int(diff.to_numpy().sum()))
    for i, j in zip(*np.where(diff)):
        key, name = diff.columns[j], diff.index[i]
        print(f"{name} {key} computed {computed.at[name, key]:.8f}, "
              f"printed {paper.at[name, key]:.3f}")


if __name__ == "__main__":
    main()
