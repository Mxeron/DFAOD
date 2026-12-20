# Benchmark data

The [manifest](../datasets.csv) lists all 20 preconstructed datasets in the order used by the [manuscript](../../paper/main.tex). The benchmark collection cited in the paper is [BELLoney/Outlier-detection](https://github.com/BELLoney/Outlier-detection).

| Source | Dataset abbreviations |
| --- | --- |
| UCI | Chess, Monk1, Vote, Iono, Spam, Wave, Wbc, Wpbc, Ann, Band, Sick, Thyr2 |
| ODDS | Card, Ecoli, Glass, Musk, Pend, Sate, Thyr1, Vert |

The manuscript describes the classes and sampling rules used to construct each dataset. The supplied CSVs are ready to use without additional sampling or splitting.

## Manifest fields

| Field | Meaning |
| --- | --- |
| `No.` | One-based row number in the dataset list |
| `Datasets` | Filename without the CSV extension, also used by `--dataset` |
| `Abbr.` | Dataset identifier in the paper and comparison tables |
| `Samples` | Number of observations, excluding the header |
| `Attributes` | Feature count, excluding the label |
| `Outliers` | Number of rows labeled 1 |

## Data columns and preprocessing

For a dataset with m attributes, the comma-separated header contains the integers 0 through m. Columns 0 through m − 1 hold numeric features. Column m is the binary label, where 0 denotes an inlier and 1 denotes an outlier. For example, Glass uses columns 0 to 8 as features and column 9 as the label.

The [runner](../../run_unified_benchmark.py) removes the label before constructing granular balls. It min–max scales each nonconstant feature whose values are all at least 1, then writes the result back in the input matrix's original numeric type. Integer matrices truncate fractional values. The remaining features are unchanged.

Keep the original row order. It determines the mapping from scores to samples and the ordering of ties at the F1 threshold. Labels are used only for evaluation.

## Verify files

[checksums.sha256](checksums.sha256) covers the exact bytes of all 20 dataset files and the manifest. Paths are relative to the repository root. Run one of these commands from that directory.

```bash
# macOS
shasum -a 256 -c data/schemas/checksums.sha256

# Linux
sha256sum -c data/schemas/checksums.sha256

# Python with the benchmark dependencies
python -m unittest discover -s tests -v
```

The dataset files use CRLF line endings and the manifest uses LF. The repository's [.gitattributes](../../.gitattributes) preserves these bytes during Git checkout.
