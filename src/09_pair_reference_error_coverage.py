import pandas as pd
from scipy.stats import pearsonr, spearmanr

coverage = pd.read_csv(
    "results/coverage_simulation/replicate_results.csv"
)

diagnostics = pd.read_csv(
    "results/reference_fit_diagnostic/replicate_diagnostics.csv"
)

estimated = coverage[
    coverage["procedure"] == "estimated_G"
][
    ["scenario", "n_cal", "replicate", "gamma", "coverage"]
].rename(columns={"coverage": "coverage_estimated"})

exact = coverage[
    coverage["procedure"] == "exact_G"
][
    ["scenario", "n_cal", "replicate", "gamma", "coverage"]
].rename(columns={"coverage": "coverage_exact"})

paired = estimated.merge(
    exact,
    on=["scenario", "n_cal", "replicate", "gamma"],
    validate="one_to_one",
)

paired["coverage_difference"] = (
    paired["coverage_estimated"] - paired["coverage_exact"]
)

error_columns = [
    "scenario",
    "n_cal",
    "replicate",
    "sample_type",
    "probability_MAE",
    "probability_RMSE",
    "mean_logit_error",
    "median_abs_logit_error",
    "p90_abs_logit_error",
    "p95_abs_logit_error",
]

errors = diagnostics[error_columns]

wide_errors = errors.pivot(
    index=["scenario", "n_cal", "replicate"],
    columns="sample_type",
)

wide_errors.columns = [
    f"{metric}_{sample_type}"
    for metric, sample_type in wide_errors.columns
]

wide_errors = wide_errors.reset_index()

paired = paired.merge(
    wide_errors,
    on=["scenario", "n_cal", "replicate"],
    validate="many_to_one",
)

error_metrics = [
    "probability_MAE_calibration_times",
    "probability_MAE_test_horizon",
    "mean_logit_error_calibration_times",
    "mean_logit_error_test_horizon",
    "p90_abs_logit_error_calibration_times",
    "p90_abs_logit_error_test_horizon",
]

rows = []

for (scenario, n_cal, gamma), group in paired.groupby(
    ["scenario", "n_cal", "gamma"]
):
    row = {
        "scenario": scenario,
        "n_cal": n_cal,
        "gamma": gamma,
        "n_pairs": len(group),
        "mean_coverage_difference": group[
            "coverage_difference"
        ].mean(),
        "sd_coverage_difference": group[
            "coverage_difference"
        ].std(),
    }

    for metric in error_metrics:
        x = group[metric]
        y = group["coverage_difference"]

        if x.nunique() > 1 and y.nunique() > 1:
            row[f"pearson_{metric}"] = pearsonr(x, y).statistic
            row[f"spearman_{metric}"] = spearmanr(x, y).statistic
        else:
            row[f"pearson_{metric}"] = float("nan")
            row[f"spearman_{metric}"] = float("nan")

    rows.append(row)

summary = pd.DataFrame(rows)

out = "results/reference_fit_diagnostic/paired_coverage_error.csv"
summary.to_csv(out, index=False)

print("\nPAIRED COVERAGE–REFERENCE ERROR DIAGNOSTIC")
print(
    summary[
        [
            "scenario",
            "n_cal",
            "gamma",
            "n_pairs",
            "mean_coverage_difference",
            "sd_coverage_difference",
            "pearson_probability_MAE_calibration_times",
            "pearson_probability_MAE_test_horizon",
            "pearson_p90_abs_logit_error_calibration_times",
            "pearson_p90_abs_logit_error_test_horizon",
        ]
    ].to_string(index=False)
)

print(f"\nFull results saved to: {out}")
