"""Run the fixed DFAOD benchmark at the paper defaults."""
import argparse

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from analyze_results import DATA, RUNS, evaluate
from model import dfaod_ball_scores, generate_granular_balls


def partition(values):
    x = values[:, :-1].copy()
    nominal = (x >= 1).all(axis=0) & (x.max(axis=0) != x.min(axis=0))
    if nominal.any():
        # Match the original experiment, including integer-only CSV files.
        x[:, nominal] = MinMaxScaler().fit_transform(x[:, nominal]).astype(x.dtype)
    balls = generate_granular_balls(x)
    centers = np.stack([ball[:, :-1].mean(axis=0) for ball in balls])
    membership = np.empty(len(x), dtype=int)
    for i, ball in enumerate(balls):
        membership[ball[:, -1].astype(int)] = i
    return centers, membership


def main():
    manifest = pd.read_csv(DATA / "datasets.csv")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", nargs="+", choices=manifest.Datasets.tolist())
    args = parser.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    for name in args.dataset or manifest.Datasets:
        values = pd.read_csv(DATA / (name + ".csv")).values
        centers, membership = partition(values)
        print(f"{name}  {len(centers)} granular balls", flush=True)
        scores = dfaod_ball_scores(centers)[membership]
        metrics = evaluate(values[:, -1], scores)
        print(*(f"{k}={v:.6f}" for k, v in metrics.items()), flush=True)
        pd.DataFrame({"score": scores}).to_csv(RUNS / (name + ".csv"), index=False)


if __name__ == "__main__":
    main()
