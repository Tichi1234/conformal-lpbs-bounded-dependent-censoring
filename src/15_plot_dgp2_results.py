from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results" / "dgp2_coverage_simulation" / "summary.csv"
OUT = ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)

scenarios = ["independent", "moderate", "strong"]
sample_sizes = [500, 2000]
fixed_procedures = ["exact_G", "estimated_G"]
gamma_values = [1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0]

scenario_titles = {
    "independent": "Independent censoring",
    "moderate": "Moderate informative censoring",
    "strong": "Strong informative censoring",
}

styles = {
    "exact_G": {
        "marker": "o",
        "linestyle": "-",
        "label": "Exact reference",
    },
    "estimated_G": {
        "marker": "s",
        "linestyle": "--",
        "label": "Estimated reference",
    },
}


def save_figure(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def subset(scenario, n_cal, procedure):
    return df[
        (df["scenario"] == scenario)
        & (df["n_cal"] == n_cal)
        & (df["procedure"] == procedure)
    ].copy()


def add_fixed_gamma_curves(ax, scenario, n_cal, y_column):
    for procedure in fixed_procedures:
        d = subset(scenario, n_cal, procedure)
        d = d[d["gamma"].astype(float).isin(gamma_values)]
        d = d.sort_values("gamma")

        ax.plot(
            d["gamma"].astype(float),
            d[y_column],
            marker=styles[procedure]["marker"],
            linestyle=styles[procedure]["linestyle"],
            label=styles[procedure]["label"],
        )


# ------------------------------------------------------------
# Figure 1: Empirical coverage versus sensitivity parameter
# ------------------------------------------------------------
fig, axes = plt.subplots(
    3, 2, figsize=(12, 13), sharex=True, sharey=True
)

for i, scenario in enumerate(scenarios):
    for j, n_cal in enumerate(sample_sizes):
        ax = axes[i, j]

        add_fixed_gamma_curves(
            ax, scenario, n_cal, "mean_coverage"
        )

        # Theoretical sensitivity parameter for each setting.
        d_true = subset(scenario, n_cal, "exact_G_true_gamma")
        if not d_true.empty:
            ax.scatter(
                d_true["mean_gamma_true"].mean(),
                d_true["mean_coverage"].mean(),
                marker="D",
                s=65,
                label="True Gamma",
                zorder=5,
            )

        # Clipped calibration weights, evaluated at Gamma=1.
        d_clip = subset(scenario, n_cal, "estimated_G_clipped")
        if not d_clip.empty:
            ax.scatter(
                d_clip["gamma"].astype(float),
                d_clip["mean_coverage"],
                marker="X",
                s=65,
                label="Estimated reference (clipped)",
                zorder=5,
            )

        ax.axhline(
            0.90, color="black", linestyle=":", linewidth=1.2
        )
        ax.set_title(
            f"{scenario_titles[scenario]} — n_cal={n_cal}"
        )
        ax.grid(alpha=0.25)
        ax.set_ylim(0.88, 0.94)

        if i == 2:
            ax.set_xlabel(r"Sensitivity parameter ($\Gamma$)")
        if j == 0:
            ax.set_ylabel("Mean empirical coverage")

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(
    handles, labels, loc="lower center", ncol=3, frameon=False
)
fig.suptitle(
    "DGP2: Coverage across sensitivity levels",
    fontsize=15,
    y=1.01,
)
fig.tight_layout(rect=[0, 0.07, 1, 0.98])
save_figure(fig, "DGP2_Figure1_coverage_vs_sensitivity")


# ------------------------------------------------------------
# Figure 2: Coverage-informativeness trade-off
# ------------------------------------------------------------
fig, axes = plt.subplots(
    3, 2, figsize=(12, 13), sharex=True, sharey=True
)

for i, scenario in enumerate(scenarios):
    for j, n_cal in enumerate(sample_sizes):
        ax = axes[i, j]

        for procedure in fixed_procedures:
            d = subset(scenario, n_cal, procedure)
            d = d[d["gamma"].astype(float).isin(gamma_values)]
            d = d.sort_values("gamma")

            ax.plot(
                d["mean_coverage"],
                d["mean_relative_bound"],
                marker=styles[procedure]["marker"],
                linestyle=styles[procedure]["linestyle"],
                label=styles[procedure]["label"],
            )

        d_true = subset(scenario, n_cal, "exact_G_true_gamma")
        if not d_true.empty:
            ax.scatter(
                d_true["mean_coverage"],
                d_true["mean_relative_bound"],
                marker="D",
                s=65,
                label="True Gamma",
                zorder=5,
            )

        d_naive = subset(scenario, n_cal, "naive")
        if not d_naive.empty:
            ax.scatter(
                d_naive["mean_coverage"],
                d_naive["mean_relative_bound"],
                marker="P",
                s=75,
                label="Naive procedure",
                zorder=5,
            )

        ax.axvline(
            0.90, color="black", linestyle=":", linewidth=1.2
        )
        ax.set_title(
            f"{scenario_titles[scenario]} — n_cal={n_cal}"
        )
        ax.grid(alpha=0.25)

        if i == 2:
            ax.set_xlabel("Mean empirical coverage")
        if j == 0:
            ax.set_ylabel("Mean relative lower-bound length")

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(
    handles, labels, loc="lower center", ncol=4, frameon=False
)
fig.suptitle(
    "DGP2: Coverage–informativeness trade-off",
    fontsize=15,
    y=1.01,
)
fig.tight_layout(rect=[0, 0.07, 1, 0.98])
save_figure(fig, "DGP2_Figure2_coverage_informativeness")


# ------------------------------------------------------------
# Figure 3: Frequency of zero lower bounds
# ------------------------------------------------------------
fig, axes = plt.subplots(
    3, 2, figsize=(12, 13), sharex=True, sharey=True
)

for i, scenario in enumerate(scenarios):
    for j, n_cal in enumerate(sample_sizes):
        ax = axes[i, j]

        add_fixed_gamma_curves(
            ax, scenario, n_cal, "mean_zero_fraction"
        )

        d_true = subset(scenario, n_cal, "exact_G_true_gamma")
        if not d_true.empty:
            ax.scatter(
                d_true["mean_gamma_true"].mean(),
                d_true["mean_zero_fraction"].mean(),
                marker="D",
                s=65,
                label="True Gamma",
                zorder=5,
            )

        ax.set_title(
            f"{scenario_titles[scenario]} — n_cal={n_cal}"
        )
        ax.grid(alpha=0.25)

        if i == 2:
            ax.set_xlabel(r"Sensitivity parameter ($\Gamma$)")
        if j == 0:
            ax.set_ylabel("Fraction of zero lower bounds")

# Use the same vertical scale as DGP1 for direct comparison.
for ax in axes.flat:
    ax.set_ylim(0, 0.20)

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(
    handles, labels, loc="lower center", ncol=3, frameon=False
)
fig.suptitle(
    "DGP2: Frequency of zero lower bounds",
    fontsize=15,
    y=1.01,
)
fig.tight_layout(rect=[0, 0.07, 1, 0.98])
save_figure(fig, "DGP2_Figure3_zero_bound_frequency")


print(f"Figures saved to: {OUT}")
for path in sorted(OUT.glob("DGP2_Figure[1-3]*")):
    print(path.name)
