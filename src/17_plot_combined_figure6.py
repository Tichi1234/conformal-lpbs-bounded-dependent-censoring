from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results/comparative/paired_reference_differences.csv"
FIG = ROOT / "results/figures"
FIG.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(SUMMARY)

scenarios = ["independent", "moderate", "strong"]
n_cal_values = [500, 2000]

colors = {"DGP1": "#2878B5", "DGP2": "#D17A22"}
markers = {"DGP1": "o", "DGP2": "s"}
linestyles = {"DGP1": "-", "DGP2": "--"}

metrics = [
    ("coverage_difference", "Coverage difference"),
    ("relative_bound_difference", "Relative-bound difference"),
]

# Establish common y-axis limits within each outcome.
metric_limits = {}
for metric, _ in metrics:
    part = df[df["metric"] == metric]
    lo = part["ci_lower"].min()
    hi = part["ci_upper"].max()
    pad = 0.12 * (hi - lo)
    metric_limits[metric] = (lo - pad, hi + pad)

# Three scenario rows and four outcome/sample-size columns.
fig, axes = plt.subplots(3, 4, figsize=(16, 8.5))

column_specs = [
    ("coverage_difference", 500, "Coverage difference\nn_cal = 500"),
    ("coverage_difference", 2000, "Coverage difference\nn_cal = 2,000"),
    ("relative_bound_difference", 500, "Relative-bound difference\nn_cal = 500"),
    ("relative_bound_difference", 2000, "Relative-bound difference\nn_cal = 2,000"),
]

for row, scenario in enumerate(scenarios):
    for col, (metric, n_cal, heading) in enumerate(column_specs):
        ax = axes[row, col]

        part_all = df[
            (df["metric"] == metric)
            & (df["scenario"] == scenario)
            & (df["n_cal"] == n_cal)
        ]

        for dgp in ["DGP1", "DGP2"]:
            part = part_all[
                part_all["dgp"] == dgp
            ].sort_values("gamma")

            if len(part) != 3:
                raise ValueError(
                    f"Expected 3 Gamma estimates for {dgp}, "
                    f"{scenario}, n_cal={n_cal}, metric={metric}; "
                    f"found {len(part)}"
                )

            mean = part["mean_difference"].to_numpy()
            lower = mean - part["ci_lower"].to_numpy()
            upper = part["ci_upper"].to_numpy() - mean

            ax.errorbar(
                part["gamma"],
                mean,
                yerr=[lower, upper],
                color=colors[dgp],
                marker=markers[dgp],
                linestyle=linestyles[dgp],
                linewidth=1.5,
                markersize=5,
                capsize=2.5,
                elinewidth=1,
            )

        ax.axhline(0, color="black", linestyle=":", linewidth=1)
        ax.set_xlim(0.8, 4.2)
        ax.set_xticks([1, 2, 4])
        ax.set_ylim(metric_limits[metric])
        ax.grid(axis="both", alpha=0.22)

        if row == 0:
            ax.set_title(heading, fontsize=10, fontweight="bold")

        if row == 2:
            ax.set_xlabel(r"Sensitivity parameter ($\Gamma$)", fontsize=9)

        if col == 0:
            ax.set_ylabel("Coverage difference", fontsize=9)
        elif col == 2:
            ax.set_ylabel("Relative-bound difference", fontsize=9)

# Scenario labels at the left of each row.
row_y = [0.79, 0.50, 0.21]
for y, scenario in zip(row_y, scenarios):
    fig.text(
        0.012, y,
        scenario.capitalize(),
        rotation=90,
        va="center",
        ha="center",
        fontsize=10,
        fontweight="bold",
    )

legend_handles = [
    Line2D(
        [0], [0],
        color=colors[dgp],
        marker=markers[dgp],
        linestyle=linestyles[dgp],
        linewidth=1.6,
        markersize=5,
        label=dgp,
    )
    for dgp in ["DGP1", "DGP2"]
]

fig.legend(
    handles=legend_handles,
    loc="upper center",
    bbox_to_anchor=(0.52, 0.965),
    ncol=2,
    frameon=False,
    fontsize=10,
)

fig.suptitle(
    "Effect of estimating the censoring reference distribution",
    y=0.995,
    fontsize=13,
)

fig.subplots_adjust(
    left=0.075,
    right=0.99,
    top=0.87,
    bottom=0.11,
    wspace=0.32,
    hspace=0.42,
)

pdf_path = FIG / "Comparative_Figure6_reference_estimation_effect.pdf"
png_path = FIG / "Comparative_Figure6_reference_estimation_effect.png"

fig.savefig(pdf_path, bbox_inches="tight")
fig.savefig(png_path, dpi=300, bbox_inches="tight")
plt.close(fig)

print("Compact combined Figure 6 created successfully.")
print(pdf_path)
print(png_path)
print("Layout: 3 rows x 4 columns.")
print("Rows: independent, moderate and strong censoring.")
print("Columns: coverage n_cal=500; coverage n_cal=2000; "
      "relative-bound n_cal=500; relative-bound n_cal=2000.")
print("DGP1 and DGP2 retain paired 95% confidence intervals.")
