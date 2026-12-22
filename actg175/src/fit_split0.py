import numpy as np
import pandas as pd
from pathlib import Path
from lifelines import CoxPHFitter, LogNormalAFTFitter

ROOT = Path(__file__).resolve().parents[1]
data = pd.read_csv(ROOT / "data/ACTG175_model_input.csv")
splits = pd.read_csv(ROOT / "data/split_assignments.csv")
split = splits[splits["split"] == 0]
d = data.merge(split[["pidnum", "partition"]], on="pidnum")

features = [
    c for c in data.columns
    if c not in ["pidnum", "days", "event", "arms"]
]

train = d[d.partition == "train"].copy()
cal = d[d.partition == "calibration"].copy()
test = d[d.partition == "test"].copy()

# Standardise using training data only.
means = train[features].mean()
scales = train[features].std(ddof=0).replace(0, 1)

for frame in [train, cal, test]:
    frame.loc[:, features] = (frame[features] - means) / scales

# Event-time model.
aft = LogNormalAFTFitter()
aft.fit(
    train[["days", "event"] + features],
    duration_col="days",
    event_col="event",
    formula=" + ".join(features),
)

m_cal = aft.predict_percentile(cal[features], p=0.90).to_numpy()
m_test = aft.predict_percentile(test[features], p=0.90).to_numpy()

# Cox model for the censoring distribution.
cox_train = train[["days"] + features].copy()
cox_train["censor_event"] = 1 - train["event"].to_numpy()

cox = CoxPHFitter(penalizer=0.01)
cox.fit(
    cox_train,
    duration_col="days",
    event_col="censor_event",
)

baseline = cox.baseline_cumulative_hazard_.iloc[:, 0]
hazard_times = baseline.index.to_numpy(dtype=float)
hazard_values = baseline.to_numpy(dtype=float)

def baseline_hazard_left(t):
    t = np.asarray(t, dtype=float)
    idx = np.searchsorted(hazard_times, t, side="left") - 1
    result = np.zeros(t.shape, dtype=float)
    valid = idx >= 0
    result[valid] = hazard_values[idx[valid]]
    return result

def censoring_survival(t, frame):
    risk = cox.predict_partial_hazard(frame[features]).to_numpy()
    H = baseline_hazard_left(np.asarray(t, dtype=float))
    return np.exp(-H * risk)

# Select tau using the prespecified training-only grid rule.
grid = np.quantile(
    train["days"],
    np.linspace(0.05, 0.95, 181),
)
risk_train = cox.predict_partial_hazard(train[features]).to_numpy()

valid_tau = []
for candidate in grid:
    H = float(baseline_hazard_left(np.array([candidate]))[0])
    G_train = np.exp(-H * risk_train)
    if np.quantile(G_train, 0.10) >= 0.50:
        valid_tau.append(candidate)

tau = max(valid_tau) if valid_tau else grid[0]

# Eligible calibration observations and truncated follow-up.
eligible = (cal["event"].to_numpy() == 1) | (
    cal["days"].to_numpy() >= tau
)
cal = cal.loc[eligible].copy()
m_cal = m_cal[eligible]

Tbar_cal = np.minimum(cal["days"].to_numpy(), tau)
scores = m_cal - Tbar_cal

G_cal = censoring_survival(Tbar_cal, cal)
G_test = censoring_survival(
    np.full(len(test), tau),
    test,
)

# Save all inputs needed for the conformal procedure.
outdir = ROOT / "results"
outdir.mkdir(exist_ok=True)

np.savez(
    outdir / "split0_inputs.npz",
    tau=tau,
    scores=scores,
    G_calibration=G_cal,
    G_test=G_test,
    predicted_test=m_test,
    calibration_pid=cal["pidnum"].to_numpy(),
    test_pid=test["pidnum"].to_numpy(),
)

print("Split 0 reconstruction")
print("Train / eligible calibration / test:",
      len(train), len(cal), len(test))
print(f"Selected tau: {tau:.4f}")
print(f"Calibration score range: {scores.min():.3f}, {scores.max():.3f}")
print(f"Calibration G range: {G_cal.min():.4f}, {G_cal.max():.4f}")
print(f"Test G range: {G_test.min():.4f}, {G_test.max():.4f}")
print("Saved: results/split0_inputs.npz")
