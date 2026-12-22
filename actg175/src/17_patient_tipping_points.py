from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results/actg175_individual_bounds_reconstructed.csv"
OUT = ROOT / "results/tipping_points"
OUT.mkdir(parents=True, exist_ok=True)

GAMMAS = [1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
T0_VALUES = [180, 365, 730]

df = pd.read_csv(INPUT)

required = {"split", "pidnum", "gamma", "lower_bound"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing columns: {missing}")

if df[list(required)].isna().any().any():
    raise ValueError("Missing values detected in required columns.")

if df.duplicated(["split", "pidnum", "gamma"]).any():
    raise ValueError("Duplicate participant-split-Gamma records.")

print("Input records:", len(df))
print("Unique splits:", df["split"].nunique())
print("Unique participants:", df["pidnum"].nunique())

wide = df.pivot(
    index=["split", "pidnum"],
    columns="gamma",
    values="lower_bound"
)

wide = wide.reindex(columns=GAMMAS)

if wide.isna().any().any():
    raise ValueError("Incomplete Gamma sequences detected.")

print("Participant-split combinations:", len(wide))

# Verify monotonicity of the calculated lower bounds.
violations = (
    wide.diff(axis=1).iloc[:, 1:] > 1e-8
).sum().sum()

print("Monotonicity violations:", int(violations))

if violations > 0:
    raise ValueError(
        "Bounds are not monotone. Investigate before calculating tipping points."
    )

all_results = []
summary_results = []

for t0 in T0_VALUES:

    # First evaluated Gamma at which the lower bound is
    # strictly below the clinical threshold.
    crossed = wide.lt(t0)

    first_crossing = crossed.apply(
        lambda row: (
            row.index[row.to_numpy().argmax()]
            if row.any()
            else np.nan
        ),
        axis=1
    )

    result = wide.reset_index()[["split", "pidnum"]].copy()
    result["t0_days"] = t0
    result["tipping_gamma"] = first_crossing.to_numpy()

    result["tipping_category"] = result["tipping_gamma"].apply(
        lambda x: f"{x:g}" if pd.notna(x) else ">6"
    )

    result["below_at_gamma_1"] = (
        wide[1.0].to_numpy() < t0
    )

    result["above_or_equal_at_gamma_6"] = (
        wide[6.0].to_numpy() >= t0
    )

    all_results.append(result)

    # Overall distribution of tipping points.
    counts = (
        result["tipping_category"]
        .value_counts()
        .reindex(["1", "1.5", "2", "3", "4", "6", ">6"], fill_value=0)
    )

    percentages = 100 * counts / len(result)

    # Calculate percentages separately within each split.
    split_percentages = (
        result.groupby(["split", "tipping_category"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["1", "1.5", "2", "3", "4", "6", ">6"],
                 fill_value=0)
    )

    split_percentages = (
        split_percentages.div(split_percentages.sum(axis=1), axis=0) * 100
    )

    for category in ["1", "1.5", "2", "3", "4", "6", ">6"]:
        summary_results.append({
            "t0_days": t0,
            "tipping_category": category,
            "n_participant_split_pairs": int(counts[category]),
            "overall_percentage": percentages[category],
            "mean_split_percentage": split_percentages[category].mean(),
            "median_split_percentage": split_percentages[category].median(),
            "p10_split_percentage": split_percentages[category].quantile(0.10),
            "p90_split_percentage": split_percentages[category].quantile(0.90)
        })

    print(f"\n{'='*65}")
    print(f"CLINICAL THRESHOLD: {t0} DAYS")
    print(f"{'='*65}")
    print(pd.DataFrame({
        "n": counts,
        "percentage": percentages.round(2)
    }).to_string())

    print("\nPercentage already below threshold at Gamma=1:",
          round(100 * result["below_at_gamma_1"].mean(), 2))

    print("Percentage remaining at/above threshold at Gamma=6:",
          round(100 * result["above_or_equal_at_gamma_6"].mean(), 2))

# Save detailed results and summaries.
detailed = pd.concat(all_results, ignore_index=True)
summary = pd.DataFrame(summary_results)

detailed.to_csv(OUT / "actg175_patient_tipping_points.csv", index=False)
summary.to_csv(OUT / "actg175_tipping_point_summary.csv", index=False)

print("\nFILES SAVED:")
print(OUT / "actg175_patient_tipping_points.csv")
print(OUT / "actg175_tipping_point_summary.csv")

print("\nTipping-point calculation completed successfully.")
