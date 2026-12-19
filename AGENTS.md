# Working on DFAOD

- Run commands from the repository root. Check changes with `python -m unittest discover -s tests -v` and `python analyze_results.py`.
- Keep the benchmark CSVs in their original row order and preserve the preprocessing dtype. Use labels only for evaluation.
- Keep new outputs in `results/runs/`. Preserve the published tables when rerunning experiments.
- Build the paper with `latexmk -pdf main.tex` in `paper/`. Keep tables inline and figures in `paper/figures/`.
