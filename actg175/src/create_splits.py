import numpy as np
import pandas as pd
from pathlib import Path

root = Path(__file__).resolve().parents[1]
df = pd.read_csv(root / "data" / "ACTG175_model_input.csv")

n = len(df)
n_train = int(0.50 * n)
n_cal = int(0.25 * n)
n_test = n - n_train - n_cal

records = []
for s in range(200):
    rng = np.random.default_rng([175, s])
    idx = rng.permutation(n)

    assignment = np.empty(n, dtype=object)
    assignment[idx[:n_train]] = "train"
    assignment[idx[n_train:n_train+n_cal]] = "calibration"
    assignment[idx[n_train+n_cal:]] = "test"

    records.append(pd.DataFrame({
        "split": s,
        "pidnum": df["pidnum"],
        "partition": assignment
    }))

result = pd.concat(records, ignore_index=True)
result.to_csv(root / "data" / "split_assignments.csv", index=False)

print("Splits:", result["split"].nunique())
print("Participants per split:", n)
print("Train / calibration / test:", n_train, n_cal, n_test)
print("Saved: data/split_assignments.csv")
