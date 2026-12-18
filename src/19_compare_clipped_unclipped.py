import pandas as pd
from pathlib import Path

ROOT = Path.cwd()

FILES = {
    "DGP1": ROOT / "results/coverage_simulation/summary.csv",
    "DGP2": ROOT / "results/dgp2_coverage_simulation/summary.csv"
}

PROCEDURES = ["estimated_G", "estimated_G_clipped"]

results = []

for dgp, path in FILES.items():

    df = pd.read_csv(path)

    # DGP1 and DGP2 use different Gamma column names.
    gamma_col = "gamma_group" if dgp == "DGP1" else "gamma"

    df[gamma_col] = pd.to_numeric(df[gamma_col], errors="coerce")

    selected = df[
        df["procedure"].isin(PROCEDURES)
        & (df[gamma_col] == 1.0)
    ].copy()

    selected["DGP"] = dgp
    selected["gamma"] = 1.0

    results.append(selected)

combined = pd.concat(results, ignore_index=True)

# Validate completeness
keys = ["DGP", "scenario", "n_cal"]

for key, group in combined.groupby(keys):
    found = set(group["procedure"])
    if found != set(PROCEDURES):
        raise ValueError(f"Incomplete comparison for {key}: {found}")

    if group["procedure"].duplicated().any():
        raise ValueError(f"Duplicate records for {key}")

# Select comparable fields
columns = [
    "DGP", "scenario", "n_cal", "procedure",
    "n_replicates", "mean_coverage",
    "mean_relative_bound", "mean_zero_fraction"
]

combined = combined[columns].sort_values(
    ["DGP", "scenario", "n_cal", "procedure"]
)

print("\nCLIPPED VERSUS UNCLIPPED AT GAMMA=1")
print(combined.to_string(index=False))

# Create paired wide-format comparison
metrics = [
    "mean_coverage",
    "mean_relative_bound",
    "mean_zero_fraction"
]

wide = combined.pivot(
    index=["DGP", "scenario", "n_cal"],
    columns="procedure",
    values=metrics
)

wide.columns = [
    f"{metric}_{procedure}"
    for metric, procedure in wide.columns
]

wide = wide.reset_index()

for metric in metrics:
    wide[f"difference_{metric}"] = (
        wide[f"{metric}_estimated_G_clipped"]
        - wide[f"{metric}_estimated_G"]
    )

print("\nPAIRED DIFFERENCES: CLIPPED MINUS UNCLIPPED")
print(wide.to_string(index=False))

# Save detailed and paired results
out1 = ROOT / "results/clipped_unclipped_detailed.csv"
out2 = ROOT / "results/clipped_unclipped_paired.csv"

combined.to_csv(out1, index=False)
wide.to_csv(out2, index=False)

# Summary ranges across calibration sample sizes
print("\nRANGES ACROSS CALIBRATION SAMPLE SIZES")

for (dgp, scenario), group in combined.groupby(["DGP", "scenario"]):

    print(f"\n{dgp} - {scenario}")

    for procedure in PROCEDURES:
        p = group[group["procedure"] == procedure]

        print(f"\n{procedure}")
        for metric in metrics:
            print(
                f"{metric}: "
                f"{p[metric].min():.6f} - "
                f"{p[metric].max():.6f}"
            )

print("\nFILES SAVED:")
print(out1)
print(out2)
