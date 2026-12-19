# Main experiment

[AUC](main/AUC.csv), [AP](main/AP.csv) and [F1](main/F1.csv) reproduce the three comparison tables in the [manuscript](../paper/main.tex). DFAOD uses the same setting on every dataset, with δ = 1.8, λ = 0.4, Max relation fusion and Min attribute aggregation.

Each CSV contains 20 dataset rows and the reported average. The 18 method columns give the individual results for deterministic methods and five-run means for stochastic methods. The final three columns give standard deviations for IForest, DeepSVDD and DIF. The average row leaves these three cells empty. Use the [manifest](../data/datasets.csv) to map abbreviations to filenames.

The original table pipeline formatted individual values to four decimals and then to three. The average row came from a separate summary computed from per-dataset scores rounded to three decimals. Averaging the displayed cells directly can change the last digit.
