import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "ACTG175_original.csv"
OUTPUT = ROOT / "data" / "ACTG175_model_input.csv"

df = pd.read_csv(SOURCE)

assert len(df) == 2139
assert df["pidnum"].is_unique
assert df["cens"].isin([0, 1]).all()
assert df["arms"].isin([0, 1, 2, 3]).all()
assert (df["days"] > 0).all()

X = pd.DataFrame(index=df.index)

continuous = ["age", "wtkg", "karnof"]
binary = ["hemo", "homo", "drugs", "oprior", "z30",
          "race", "gender", "symptom"]

for col in continuous + binary:
    X[col] = df[col].astype(float)

X["log_preanti"] = np.log1p(df["preanti"])
X["log_cd40"] = np.log1p(df["cd40"])
X["log_cd80"] = np.log(df["cd80"])

for arm in [1, 2, 3]:
    X[f"arm{arm}"] = (df["arms"] == arm).astype(float)

assert X.shape == (len(df), 17)
assert not X.isna().any().any()
assert np.isfinite(X.to_numpy()).all()

out = pd.concat([
    df[["pidnum", "days", "cens", "arms"]].rename(
        columns={"cens": "event"}
    ),
    X
], axis=1)

out.to_csv(OUTPUT, index=False)

print("Output:", OUTPUT)
print("Rows:", len(out))
print("Predictors:", X.shape[1])
print("Events:", int(out["event"].sum()))
print("Censored:", int((out["event"] == 0).sum()))
print("Feature columns:", ", ".join(X.columns))
