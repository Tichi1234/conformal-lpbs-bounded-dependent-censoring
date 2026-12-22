from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results/actg175_individual_bounds_reconstructed.csv"
DATA = ROOT / "results/tipping_points"
FIG = ROOT / "results/figures"

DATA.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

GAMMAS = [1, 1.5, 2, 3, 4, 6]
T0_VALUES = [180, 365, 730]
CATEGORIES = ["1", "1.5", "2", "3", "4", "6", ">6"]

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "legend.fontsize": 9,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False
})

# ==========================================================
# LOAD AND VALIDATE
# ==========================================================

df = pd.read_csv(INPUT)

keys = ["split", "pidnum", "gamma"]

if df.duplicated(keys).any():
    raise ValueError("Duplicate participant-split-Gamma records.")

wide = df.pivot(
    index=["split", "pidnum"],
    columns="gamma",
    values="lower_bound"
).reindex(columns=GAMMAS)

if wide.isna().any().any():
    raise ValueError("Incomplete Gamma profiles.")

violations = (
    wide.diff(axis=1).iloc[:, 1:] > 1e-8
).sum().sum()

print("Records:", len(df))
print("Splits:", df["split"].nunique())
print("Unique participants:", df["pidnum"].nunique())
print("Participant-split pairs:", len(wide))
print("Monotonicity violations:", int(violations))

if violations:
    raise ValueError("Monotonicity failure.")

# ==========================================================
# A. COMBINED MAIN FIGURE: TWO PANELS
# ==========================================================

# Panel A: unique-participant tipping points
# First aggregate bounds across appearances in different splits.

patient_bounds = (
    wide.groupby(level="pidnum").median()
    .reindex(columns=GAMMAS)
)

crossed365 = patient_bounds.lt(365)

first365 = crossed365.apply(
    lambda row: (
        row.index[row.to_numpy().argmax()]
        if row.any() else np.nan
    ),
    axis=1
)

category365 = first365.map(
    lambda x: f"{x:g}" if pd.notna(x) else ">6"
)

counts = (
    category365.value_counts()
    .reindex(CATEGORIES, fill_value=0)
)

percentages = 100 * counts / len(patient_bounds)

# Panel B: unique-participant threshold retention
retention = {}

for t0 in T0_VALUES:
    retention[t0] = [
        100 * patient_bounds[g].ge(t0).mean()
        for g in GAMMAS
    ]

fig, axes = plt.subplots(
    1, 2, figsize=(13, 5.2),
    gridspec_kw={"width_ratios": [1, 1.2]}
)

# Panel A
ax = axes[0]

bars = ax.bar(
    CATEGORIES,
    percentages.values,
    width=0.68
)

for bar, n, pct in zip(bars, counts.values, percentages.values):
    ax.annotate(
        f"{pct:.1f}%\n(n={n:,})",
        (bar.get_x() + bar.get_width()/2, bar.get_height()),
        xytext=(0, 4),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8
    )

ax.set_title("(a) Tipping points at 365 days")
ax.set_xlabel(r"First evaluated tipping point ($\Gamma^\dagger$)")
ax.set_ylabel("Participants (%)")
ax.set_ylim(0, max(percentages.values) * 1.22)
ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)

# Panel B
ax = axes[1]

for t0 in T0_VALUES:
    ax.plot(
        GAMMAS,
        retention[t0],
        marker="o",
        linewidth=2,
        markersize=5,
        label=f"{t0} days"
    )

ax.set_title("(b) Retention of clinical time thresholds")
ax.set_xlabel(r"Sensitivity parameter ($\Gamma$)")
ax.set_ylabel("Participants retaining threshold (%)")
ax.set_xticks(GAMMAS)
ax.set_ylim(0, 105)
ax.grid(alpha=0.25)
ax.legend(title="Clinical threshold", frameon=False)

fig.suptitle(
    "Patient-level sensitivity tipping points in ACTG 175",
    fontsize=14
)

fig.tight_layout(rect=[0, 0, 1, 0.94])

fig.savefig(
    FIG / "Figure5_ACTG175_Combined_Tipping.pdf",
    bbox_inches="tight"
)
fig.savefig(
    FIG / "Figure5_ACTG175_Combined_Tipping.png",
    bbox_inches="tight"
)
plt.close(fig)

# Save unique-patient tipping points
pd.DataFrame({
    "pidnum": patient_bounds.index,
    "tipping_gamma_365": first365.values,
    "tipping_category_365": category365.values
}).to_csv(
    DATA / "unique_patient_tipping_365days.csv",
    index=False
)

# ==========================================================
# B. REPEATED-SPLIT TIPPING POINTS
# ==========================================================

split_results = []
split_tipping_results = []

for t0 in T0_VALUES:

    crossed = wide.lt(t0)

    # First crossing for every participant in every split
    first = crossed.apply(
        lambda row: (
            row.index[row.to_numpy().argmax()]
            if row.any() else np.nan
        ),
        axis=1
    )

    split_tip = wide.reset_index()[["split", "pidnum"]].copy()
    split_tip["t0_days"] = t0
    split_tip["tipping_gamma"] = first.to_numpy()

    split_tip["tipping_category"] = split_tip[
        "tipping_gamma"
    ].map(lambda x: f"{x:g}" if pd.notna(x) else ">6")

    split_tipping_results.append(split_tip)

    # For each split, calculate the percentage below t0
    for gamma in GAMMAS:
        temp = crossed[gamma].groupby(level="split").mean() * 100

        for split, pct in temp.items():
            split_results.append({
                "t0_days": t0,
                "gamma": gamma,
                "split": split,
                "percentage_below_threshold": pct
            })

split_tipping = pd.concat(
    split_tipping_results, ignore_index=True
)

split_percentages = pd.DataFrame(split_results)

split_tipping.to_csv(
    DATA / "repeated_split_tipping_points.csv",
    index=False
)

split_percentages.to_csv(
    DATA / "repeated_split_threshold_percentages.csv",
    index=False
)

# ==========================================================
# C. SUMMARY OF BETWEEN-SPLIT VARIATION
# ==========================================================

split_summary = (
    split_percentages.groupby(["t0_days", "gamma"])
    ["percentage_below_threshold"]
    .agg(
        mean="mean",
        sd="std",
        median="median",
        p10=lambda x: x.quantile(0.10),
        p90=lambda x: x.quantile(0.90),
        minimum="min",
        maximum="max"
    )
    .reset_index()
)

split_summary.to_csv(
    DATA / "repeated_split_tipping_summary.csv",
    index=False
)

# ==========================================================
# D. PARTICIPANT-LEVEL STABILITY ACROSS SPLITS
# ==========================================================

stability = []

for t0 in T0_VALUES:

    part = split_tipping[
        split_tipping["t0_days"] == t0
    ].copy()

    for pid, group in part.groupby("pidnum"):

        labels = group["tipping_category"]
        numeric = group["tipping_gamma"]

        frequencies = labels.value_counts(normalize=True)

        modal = frequencies.index[0]
        modal_frequency = frequencies.iloc[0]

        stability.append({
            "t0_days": t0,
            "pidnum": pid,
            "n_splits": len(group),
            "modal_tipping_category": modal,
            "modal_category_percentage": 100 * modal_frequency,
            "minimum_finite_tipping": numeric.min(),
            "maximum_finite_tipping": numeric.max(),
            "proportion_never_crossed": labels.eq(">6").mean()
        })

stability = pd.DataFrame(stability)

stability.to_csv(
    DATA / "participant_tipping_stability.csv",
    index=False
)

# ==========================================================
# E. SUPPLEMENTARY FIGURE: SPLIT-LEVEL VARIATION
# ==========================================================

fig, ax = plt.subplots(figsize=(9, 5.5))

for t0 in T0_VALUES:

    part = split_summary[
        split_summary["t0_days"] == t0
    ].sort_values("gamma")

    ax.plot(
        part["gamma"],
        part["mean"],
        marker="o",
        linewidth=2,
        label=f"{t0} days"
    )

    ax.fill_between(
        part["gamma"].to_numpy(),
        part["p10"].to_numpy(),
        part["p90"].to_numpy(),
        alpha=0.15
    )

ax.set_title("Between-split variation in threshold crossings")
ax.set_xlabel(r"Sensitivity parameter ($\Gamma$)")
ax.set_ylabel("Participants below threshold (%)")
ax.set_xticks(GAMMAS)
ax.set_ylim(0, 100)
ax.grid(alpha=0.25)
ax.legend(title="Clinical threshold", frameon=False)

fig.tight_layout()

fig.savefig(
    FIG / "FigureS_ACTG175_Split_Stability.pdf",
    bbox_inches="tight"
)
fig.savefig(
    FIG / "FigureS_ACTG175_Split_Stability.png",
    bbox_inches="tight"
)
plt.close(fig)

# ==========================================================
# F. PRINT RESULTS
# ==========================================================

print("\nMAIN FIGURE SAVED:")
print(FIG / "Figure5_ACTG175_Combined_Tipping.pdf")

print("\nREPEATED-SPLIT SUMMARY")
print(split_summary.round(2).to_string(index=False))

print("\nPARTICIPANT-LEVEL STABILITY: 365 DAYS")

stab365 = stability[stability["t0_days"] == 365]

print(
    stab365[
        ["n_splits", "modal_category_percentage"]
    ].describe().round(2).to_string()
)

print("\nPERCENTAGE WITH AT LEAST 80% MODAL-CATEGORY AGREEMENT:")
print(
    100 * (stab365["modal_category_percentage"] >= 80).mean()
)

print("\nALL OUTPUTS SAVED IN:")
print(DATA)
