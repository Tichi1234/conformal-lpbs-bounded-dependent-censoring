from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/tipping_points"
OUT = ROOT / "results/figures"
OUT.mkdir(parents=True, exist_ok=True)

# Consistent publication formatting
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False
})

categories = ["1", "1.5", "2", "3", "4", "6", ">6"]
gammas = [1, 1.5, 2, 3, 4, 6]

# ---------------------------------------------------------
# FIGURE 5: Distribution of tipping points at 365 days
# ---------------------------------------------------------

d = pd.read_csv(DATA / "unique_patient_tipping_365days.csv")

counts = (
    d["tipping_category"]
    .value_counts()
    .reindex(categories, fill_value=0)
)

percentages = 100 * counts / len(d)

fig, ax = plt.subplots(figsize=(9, 5.5))

bars = ax.bar(
    categories,
    percentages.values,
    width=0.65
)

for bar, count, pct in zip(bars, counts.values, percentages.values):
    ax.text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height() + 0.8,
        f"{pct:.1f}%\n(n={count:,})",
        ha="center",
        va="bottom",
        fontsize=9
    )

ax.set_xlabel(r"First evaluated tipping point ($\Gamma^\dagger$)")
ax.set_ylabel("Participants (%)")
ax.set_title("Patient-level sensitivity tipping points at 365 days")
ax.set_ylim(0, max(percentages.values) * 1.22)
ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)

fig.tight_layout()

fig.savefig(
    OUT / "Figure5_ACTG175_Tipping_Distribution.pdf",
    bbox_inches="tight"
)
fig.savefig(
    OUT / "Figure5_ACTG175_Tipping_Distribution.png",
    bbox_inches="tight"
)
plt.close(fig)

# ---------------------------------------------------------
# FIGURE 6: Proportion retaining each clinical threshold
# ---------------------------------------------------------

s = pd.read_csv(DATA / "unique_patient_tipping_summary.csv")

thresholds = [180, 365, 730]

fig, ax = plt.subplots(figsize=(9, 5.5))

for t0 in thresholds:
    part = s[s["t0_days"] == t0].sort_values("gamma")

    # Percentage whose median bound is at or above t0
    retained = 100 - part["percentage_below_threshold"]

    ax.plot(
        part["gamma"],
        retained,
        marker="o",
        linewidth=2,
        markersize=6,
        label=f"{t0} days"
    )

ax.set_xlabel(r"Sensitivity parameter ($\Gamma$)")
ax.set_ylabel("Participants retaining the time threshold (%)")
ax.set_title("Retention of clinical time thresholds under sensitivity analysis")

ax.set_xticks(gammas)
ax.set_ylim(0, 105)
ax.grid(alpha=0.25)
ax.legend(title="Clinical threshold", frameon=False)

fig.tight_layout()

fig.savefig(
    OUT / "Figure6_ACTG175_Threshold_Retention.pdf",
    bbox_inches="tight"
)
fig.savefig(
    OUT / "Figure6_ACTG175_Threshold_Retention.png",
    bbox_inches="tight"
)
plt.close(fig)

print("\nFIGURES GENERATED SUCCESSFULLY")
for f in [
    "Figure5_ACTG175_Tipping_Distribution.pdf",
    "Figure5_ACTG175_Tipping_Distribution.png",
    "Figure6_ACTG175_Threshold_Retention.pdf",
    "Figure6_ACTG175_Threshold_Retention.png"
]:
    print(OUT / f)

print("\nPrimary 365-day tipping-point distribution:")
print(pd.DataFrame({
    "Participants": counts,
    "Percentage": percentages.round(2)
}).to_string())

print("\nThreshold-retention percentages:")
for t0 in thresholds:
    part = s[s["t0_days"] == t0].sort_values("gamma")
    print(f"\n{t0} days")
    print(pd.DataFrame({
        "Gamma": part["gamma"],
        "Retaining threshold (%)":
            (100-part["percentage_below_threshold"]).round(2)
    }).to_string(index=False))
