from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

FILES = {
    "DGP1": ROOT / "results/coverage_simulation/replicate_results.csv",
    "DGP2": ROOT / "results/dgp2_coverage_simulation/replicate_results.csv",
}

SCENARIOS = ["independent", "moderate", "strong"]
N_CAL_VALUES = [500, 2000]
GAMMAS = [1.0, 2.0, 4.0]
PROCEDURES = ["exact_G", "estimated_G"]

STYLES = {
    ("DGP1", "exact_G"): ("-", "o", "#1f77b4"),
    ("DGP1", "estimated_G"): ("--", "s", "#ff7f0e"),
    ("DGP2", "exact_G"): ("-.", "^", "#2ca02c"),
    ("DGP2", "estimated_G"): (":", "D", "#d62728"),
}

# ------------------------------------------------------------
# Publication typography
# Final width: 183 mm = 7.20 inches
# ------------------------------------------------------------

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 7.5,
    "axes.labelsize": 8,
    "axes.titlesize": 7.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 600,
})

# ------------------------------------------------------------
# Load and validate data
# ------------------------------------------------------------

data = {}

for dgp, path in FILES.items():

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    required = {
        "scenario", "n_cal", "replicate", "gamma",
        "procedure", "coverage", "relative_mean_bound",
        "status"
    }

    missing = required.difference(df.columns)

    if missing:
        raise ValueError(f"{dgp}: missing columns {sorted(missing)}")

    df = df[
        df["procedure"].isin(PROCEDURES)
        & df["gamma"].isin(GAMMAS)
    ].copy()

    keys = ["scenario", "n_cal", "replicate", "gamma"]
    counts = df.groupby(keys)["procedure"].nunique()

    if len(df) != 18000:
        raise ValueError(
            f"{dgp}: expected 18,000 records; found {len(df)}"
        )

    if not (counts == 2).all():
        raise ValueError(f"{dgp}: incomplete exact/estimated pairs")

    if df.duplicated(keys + ["procedure"]).any():
        raise ValueError(f"{dgp}: duplicate records")

    if not df["status"].isin(["success", "ok"]).all():
        raise ValueError(f"{dgp}: unsuccessful records")

    data[dgp] = df

print("Validated both datasets: 9,000 records per DGP.")

# ------------------------------------------------------------
# Create figure at final publication dimensions
# ------------------------------------------------------------

fig = plt.figure(figsize=(7.20, 7.15))

gs = fig.add_gridspec(
    3, 5,
    width_ratios=[1, 1, 0.20, 1, 1],
    left=0.085,
    right=0.985,
    bottom=0.13,
    top=0.825,
    wspace=0.42,
    hspace=0.48
)

axes = np.empty((3, 4), dtype=object)

for i in range(3):
    for j in range(4):
        col = j if j < 2 else j + 1
        axes[i, j] = fig.add_subplot(gs[i, col])

# ------------------------------------------------------------
# Plot all 12 panels
# ------------------------------------------------------------

for i, scenario in enumerate(SCENARIOS):

    for j, n_cal in enumerate(N_CAL_VALUES):

        coverage_ax = axes[i, j]
        tradeoff_ax = axes[i, j + 2]

        for dgp in ["DGP1", "DGP2"]:

            subset = data[dgp].query(
                "scenario == @scenario and n_cal == @n_cal"
            )

            for procedure in PROCEDURES:

                part = subset[
                    subset["procedure"] == procedure
                ]

                linestyle, marker, color = STYLES[
                    (dgp, procedure)
                ]

                # Panel A: empirical coverage
                coverage_summary = (
                    part.groupby("gamma")["coverage"]
                    .agg(["mean", "std", "count"])
                    .reindex(GAMMAS)
                )

                se = (
                    coverage_summary["std"]
                    / np.sqrt(coverage_summary["count"])
                )

                ci = 1.96 * se

                coverage_ax.errorbar(
                    coverage_summary.index,
                    coverage_summary["mean"],
                    yerr=ci,
                    linestyle=linestyle,
                    marker=marker,
                    color=color,
                    capsize=2,
                    capthick=0.7,
                    elinewidth=0.8,
                    linewidth=1.2,
                    markersize=3.5,
                    label=f"{dgp}, "
                          f"{'exact' if procedure == 'exact_G' else 'estimated'} reference",
                )

                # Panel B: coverage-informativeness
                tradeoff_summary = (
                    part.groupby("gamma")
                    .agg(
                        coverage=("coverage", "mean"),
                        relative_bound=("relative_mean_bound", "mean"),
                    )
                    .reindex(GAMMAS)
                )

                tradeoff_ax.plot(
                    tradeoff_summary["relative_bound"],
                    tradeoff_summary["coverage"],
                    linestyle=linestyle,
                    marker=marker,
                    color=color,
                    linewidth=1.2,
                    markersize=3.5,
                )

                # Gamma labels
                for gamma, row in tradeoff_summary.iterrows():
                    tradeoff_ax.annotate(
                        f"{gamma:g}",
                        (row["relative_bound"], row["coverage"]),
                        xytext=(3, 3),
                        textcoords="offset points",
                        fontsize=7,
                    )

        # Panel A formatting
        coverage_ax.axhline(
            0.90,
            color="black",
            linestyle=":",
            linewidth=0.9,
        )

        coverage_ax.set_xticks(GAMMAS)
        coverage_ax.set_ylim(0.80, 1.00)
        coverage_ax.grid(alpha=0.20, linewidth=0.5)
        coverage_ax.set_title(
            f"{scenario.capitalize()}, $n_{{cal}}$={n_cal}",
            pad=4,
        )

        # Panel B formatting
        tradeoff_ax.axvline(
            1.0,
            color="grey",
            linestyle=":",
            linewidth=0.9,
        )

        tradeoff_ax.set_ylim(0.80, 1.00)
        tradeoff_ax.grid(alpha=0.20, linewidth=0.5)
        tradeoff_ax.set_title(
            f"{scenario.capitalize()}, $n_{{cal}}$={n_cal}",
            pad=4,
        )

                # Axis labels only where necessary
        if j == 0:
            coverage_ax.set_ylabel("Empirical coverage")
            tradeoff_ax.set_ylabel("Empirical coverage")

        if i == 2:
            coverage_ax.set_xlabel(
                r"Sensitivity parameter ($\Gamma$)"
            )

            # Remove individual labels from panel (b).
            # A single shared label is added below.
            tradeoff_ax.set_xlabel("")

# ------------------------------------------------------------
# Panel headings
# ------------------------------------------------------------

fig.text(
    0.285, 0.875,
    "(a) Empirical coverage",
    ha="center",
    fontsize=9,
    fontweight="bold",
)

fig.text(
    0.745, 0.875,
    "(b) Coverage-informativeness trade-off",
    ha="center",
    fontsize=9,
    fontweight="bold",
)
# Shared x-axis label for panel (b)
fig.text(
    0.75, 0.092,
    "Relative mean lower-bound magnitude",
    ha="center",
    va="center",
    fontsize=8,
)
# ------------------------------------------------------------
# Shared legend with exact requested labels
# ------------------------------------------------------------

legend_handles = []

legend_labels = {
    ("DGP1", "exact_G"): "DGP1, exact reference",
    ("DGP1", "estimated_G"): "DGP1, estimated reference",
    ("DGP2", "exact_G"): "DGP2, exact reference",
    ("DGP2", "estimated_G"): "DGP2, estimated reference",
}

for key, (linestyle, marker, color) in STYLES.items():

    legend_handles.append(
        Line2D(
            [0], [0],
            color=color,
            linestyle=linestyle,
            marker=marker,
            linewidth=1.2,
            markersize=3.5,
            label=legend_labels[key],
        )
    )

legend_handles.extend([
    Line2D(
        [0], [0],
        color="black",
        linestyle=":",
        linewidth=0.9,
        label="Nominal coverage = 0.90",
    ),
    Line2D(
        [0], [0],
        color="grey",
        linestyle=":",
        linewidth=0.9,
        label="Relative bound = 1",
    )
])

fig.legend(
    handles=legend_handles,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.96),
    ncol=3,
    frameon=False,
    columnspacing=1.3,
    handlelength=2.0,
    handletextpad=0.5,
    labelspacing=0.7,
    fontsize=7.5,
)

fig.suptitle(
    "Coverage and informativeness under common sensitivity parameters",
    fontsize=9.5,
    y=0.995,
)

# ------------------------------------------------------------
# Save publication outputs
# ------------------------------------------------------------

pdf_path = FIG / "Comparative_Figure4_merged_coverage_tradeoff_183mm.pdf"
png_path = FIG / "Comparative_Figure4_merged_coverage_tradeoff_183mm.png"

fig.savefig(pdf_path, bbox_inches="tight")
fig.savefig(png_path, dpi=600, bbox_inches="tight")

plt.close(fig)

print("\nPublication figure generated successfully.")
print("Target width: 183 mm")
print("Tick labels: 7.5 pt")
print("Axis labels: 8 pt")
print("Legend labels: 7.5 pt")
print("All four DGP/reference combinations retained.")

print("\nSaved:")
print(pdf_path)
print(png_path)
