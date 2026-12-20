"""Check the default model and the published comparison tables."""
import hashlib
import re
import unittest

import numpy as np
import pandas as pd

from analyze_results import DATA, METRICS, ROOT, evaluate, predict, printed_value, published_results
from model import dfaod_ball_scores
from run_unified_benchmark import partition


class TestBenchmark(unittest.TestCase):
    def test_data_checksums(self):
        lines = (DATA / "schemas" / "checksums.sha256").read_text().splitlines()
        checked = set()
        for line in lines:
            expected, filename = line.split("  ", 1)
            path = ROOT / filename
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected, filename)
            checked.add(path)
        self.assertEqual(checked, set(DATA.glob("*.csv")))

    def test_boundary_tie(self):
        self.assertEqual(np.flatnonzero(predict(np.ones(11))).tolist(), [9, 10])

    def test_glass(self):
        values = pd.read_csv(DATA / "glass.csv").values
        centers, membership = partition(values)
        self.assertEqual(len(centers), 98)
        scores = dfaod_ball_scores(centers)[membership]
        metrics = evaluate(values[:, -1], scores)
        paper = published_results()
        for key in METRICS:
            self.assertEqual(printed_value(metrics[key]), paper.at["Glass", key])

    def test_datasets(self):
        manifest = pd.read_csv(DATA / "datasets.csv")
        self.assertEqual(len(manifest), 20)
        for _, info in manifest.iterrows():
            values = pd.read_csv(DATA / (info.Datasets + ".csv")).values
            self.assertEqual(values.shape, (info.Samples, info.Attributes + 1))
            self.assertEqual(set(values[:, -1]), {0, 1})
            self.assertEqual(values[:, -1].sum(), info.Outliers)

    def test_paper_tables(self):
        tex = (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
        manifest = pd.read_csv(DATA / "datasets.csv")
        for key, title in zip(METRICS, ("AUC", "AP", "F1-score")):
            table = pd.read_csv(ROOT / "results" / "main" / f"{key}.csv",
                                index_col="Dataset")
            self.assertEqual(list(table.index), list(manifest["Abbr."]) + ["Average"])
            block = tex.split(title + " results of 18 methods on 20 datasets.")[1]
            lines = [s for s in block.split(r"\end{tabular}")[0].splitlines()
                     if s.count("&") == 18]
            methods = re.findall(r"\\textbf\{([^}]+)\}", lines[0])[1:]
            self.assertEqual(methods, list(table.columns[:18]))
            self.assertEqual(len(lines), 22)
            for name, line in zip(table.index, lines[1:]):
                label, *cells = line.split("&")
                self.assertIn(name, label)
                for method, cell in zip(methods, cells):
                    numbers = re.findall(r"\d\.\d+", cell)
                    self.assertEqual(float(numbers[0]), table.at[name, method])
                    if len(numbers) == 2:
                        self.assertEqual(float(numbers[1]), table.at[name, method + "_std"])


if __name__ == "__main__":
    unittest.main()
