# Data and implementation notes

The [benchmark collection](https://github.com/BELLoney/Outlier-detection) cited in the manuscript provides the UCI and ODDS datasets. The [manifest](../data/datasets.csv) lists the file stems, abbreviations, dimensions and outlier counts. The manuscript describes the construction of each dataset.

Each CSV has a header row. All columns except the final label are features. Preserve row order for the granular-ball partition and the stable F1 decision rule. Before partitioning, the runner applies min–max scaling to nonconstant columns whose values are all at least one. It writes the scaled values back using the original matrix dtype, as in the benchmark. On integer-only inputs this truncates fractional values, which matters for Monk1.

The CPU implementation uses float64 and the rank-one expression for each attribute's reconstruction matrix. Small differences in the scores can affect ties. The comparison tables preserve the published precision and use the manuscript names GFDM and DFAOD for the original experiment identifiers GFDOD and MPOD.

The manuscript source uses repository-relative paths for the bibliography and figures. Its tables remain in the main LaTeX file.
