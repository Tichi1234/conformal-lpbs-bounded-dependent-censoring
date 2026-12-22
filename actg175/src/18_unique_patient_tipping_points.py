import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results/actg175_individual_bounds_reconstructed.csv"
OUT = ROOT / "results/tipping_points"

df = pd.read_csv(INPUT)

gammas = [1, 1.5, 2, 3, 4, 6]
thresholds = [180, 365, 730]

# Aggregate repeated split predictions within each participant.
patient_bounds = (
    df.groupby(["pidnum", "gamma"])["lower_bound"]
    .median()
    .unstack("gamma")
    .reindex(columns=gammas)
)

if patient_bounds.isna().any().any():
    raise ValueError("Incomplete participant-level Gamma profiles.")

violations = (
    patient_bounds.diff(axis=1).iloc[:, 1:] > 1e-8
).sum().sum()

print("Unique participants:", len(patient_bounds))
print("Median-bound monotonicity violations:", int(violations))

if violations:
    raise ValueError("Investigate monotonicity before proceeding.")

results = []

for t0 in thresholds:
    crossed = patient_bounds.lt(t0)

    first = crossed.apply(
        lambda row: (
            row.index[row.to_numpy().argmax()]
            if row.any() else np.nan
        ),
        axis=1
    )

    category = first.map(
        lambda x: f"{x:g}" if pd.notna(x) else ">6"
    )

    print(f"\nTIPPING POINTS: {t0} DAYS")
    print(category.value_counts().reindex(
        ["1", "1.5", "2", "3", "4", "6", ">6"],
        fill_value=0
    ).to_string())

    for gamma in gammas:
        results.append({
            "t0_days": t0,
            "gamma": gamma,
            "participants_below_threshold": int(crossed[gamma].sum()),
            "percentage_below_threshold":
                100 * crossed[gamma].mean()
        })

    patient_bounds.loc[:, gammas].to_csv(
        OUT / f"patient_median_bounds_{t0}days.csv"
    )

    pd.DataFrame({
        "pidnum": patient_bounds.index,
        "tipping_gamma": first.values,
        "tipping_category": category.values
    }).to_csv(
        OUT / f"unique_patient_tipping_{t0}days.csv",
        index=False
    )

summary = pd.DataFrame(results)
summary.to_csv(
    OUT / "unique_patient_tipping_summary.csv",
    index=False
)

print("\nSaved unique-patient summaries in:", OUT)
print("\n", summary.to_string(index=False))
