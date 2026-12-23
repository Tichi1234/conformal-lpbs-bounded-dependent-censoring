
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

GAMMAS = [1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
THRESHOLDS = [0.4, 0.5, 0.6]

COLORS = {
    0.4: "#1f77b4",
    0.5: "#ff7f0e",
    0.6: "#2ca02c"
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False
})


# ============================================================
# Load and validate threshold-specific results
# ============================================================

split_frames = []
individual_frames = []

for c in THRESHOLDS:

    suffix = f"c{int(c * 10):02d}"

    split_file = RESULTS / f"actg175_bounds_{suffix}.csv"
    individual_file = (
        RESULTS / f"actg175_individual_bounds_{suffix}.csv"
    )

    if not split_file.exists():
        raise FileNotFoundError(split_file)

    if not individual_file.exists():
        raise FileNotFoundError(individual_file)

    split = pd.read_csv(split_file)
    individual = pd.read_csv(individual_file)

    # Validate split-level results.
    required_split = {
        "split", "gamma", "tau", "n_calibration",
        "median_bound", "mean_bound", "zero_fraction"
    }

    if not required_split.issubset(split.columns):
        raise ValueError(
            f"Missing split-summary columns for threshold {c}"
        )

    if len(split) != 1200:
        raise ValueError(
            f"Expected 1,200 split records for c={c}; "
            f"found {len(split)}"
        )

    if split["split"].nunique() != 200:
        raise ValueError(f"Expected 200 splits for c={c}")

    if sorted(split["gamma"].unique()) != GAMMAS:
        raise ValueError(f"Unexpected Gamma values for c={c}")

    split["G_threshold"] = c
    individual["G_threshold"] = c

    split_frames.append(split)
    individual_frames.append(individual)

split_all = pd.concat(split_frames, ignore_index=True)
individual_all = pd.concat(individual_frames, ignore_index=True)

print("Loaded split summaries:", len(split_all))
print("Loaded individual predictions:", len(individual_all))


# ============================================================
# TABLE B3: Aggregate horizon-threshold sensitivity
# ============================================================

table_B3 = (
    split_all
    .groupby(["G_threshold", "gamma"])
    .agg(
        median_of_split_medians=("median_bound", "median"),
        p10_split_medians=(
            "median_bound",
            lambda x: x.quantile(0.10)
        ),
        p90_split_medians=(
            "median_bound",
            lambda x: x.quantile(0.90)
        ),
        median_zero_fraction=("zero_fraction", "median"),
        p90_zero_fraction=(
            "zero_fraction",
            lambda x: x.quantile(0.90)
        ),
        median_tau=("tau", "median"),
        median_ncal=("n_calibration", "median")
    )
    .reset_index()
)

table_B3 = table_B3.sort_values(
    ["G_threshold", "gamma"]
).reset_index(drop=True)

if len(table_B3) != 18:
    raise ValueError("Table B3 must contain 18 rows.")

csv_path = RESULTS / "Table_B3_horizon_threshold_sensitivity.csv"
tex_path = RESULTS / "Table_B3_horizon_threshold_sensitivity.tex"

table_B3_output = table_B3.rename(
    columns={"G_threshold": "c"}
)

table_B3_output.to_csv(csv_path, index=False)

# Generate LaTeX table directly without requiring Jinja2.
latex_lines = [
    r"\begin{table}[htbp]",
    r"\centering",
    r"\caption{Sensitivity of ACTG 175 lower predictive bounds to the horizon-selection threshold.}",
    r"\label{tab:ACTG175_horizon_threshold_sensitivity}",
    r"\begin{tabular}{ccrrrrrrr}",
    r"\toprule",
    r"$c$ & $\Gamma$ & Median & P10 & P90 & "
    r"Median zero & P90 zero & Median $\tau$ & Median $n_{\mathrm{cal}}$ \\",
    r"\midrule"
]

for _, row in table_B3.iterrows():
    latex_lines.append(
        f"{row['G_threshold']:.1f} & "
        f"{row['gamma']:g} & "
        f"{row['median_of_split_medians']:.2f} & "
        f"{row['p10_split_medians']:.2f} & "
        f"{row['p90_split_medians']:.2f} & "
        f"{row['median_zero_fraction']:.4f} & "
        f"{row['p90_zero_fraction']:.4f} & "
        f"{row['median_tau']:.2f} & "
        f"{row['median_ncal']:.1f} \\\\"
    )

latex_lines.extend([
    r"\bottomrule",
    r"\end{tabular}",
    r"\end{table}"
])

tex_path.write_text("\n".join(latex_lines) + "\n")



# ============================================================
# FIGURE 1: Aggregate horizon sensitivity
# ============================================================

fig, ax = plt.subplots(figsize=(10, 5.5))

for c in THRESHOLDS:

    part = table_B3[
        table_B3["G_threshold"] == c
    ].sort_values("gamma")

    x = part["gamma"].to_numpy()
    median = part["median_of_split_medians"].to_numpy()
    lower = part["p10_split_medians"].to_numpy()
    upper = part["p90_split_medians"].to_numpy()

    ax.plot(
        x,
        median,
        marker="o",
        linewidth=2,
        markersize=6,
        color=COLORS[c],
        label=rf"$c = {c:g}$"
    )

    ax.fill_between(
        x,
        lower,
        upper,
        color=COLORS[c],
        alpha=0.15
    )

ax.set_xlabel(r"Sensitivity parameter ($\Gamma$)")
ax.set_ylabel("Median lower prediction bound (days)")
ax.set_title(
    "Sensitivity of lower prediction bounds to horizon selection"
)

ax.set_xticks(GAMMAS)
ax.grid(alpha=0.25)
ax.legend(frameon=False)

fig.tight_layout()

fig.savefig(
    FIGURES / "Figure3_ACTG175_Horizon_Sensitivity.pdf",
    bbox_inches="tight"
)

fig.savefig(
    FIGURES / "Figure3_ACTG175_Horizon_Sensitivity.png",
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# FIGURE 2: Individual-level paired differences
# ============================================================

# Match the same participant within the same random split
# across the two alternative horizon thresholds.

individual_04 = individual_all[
    individual_all["G_threshold"] == 0.4
].copy()

individual_06 = individual_all[
    individual_all["G_threshold"] == 0.6
].copy()

keys = ["split", "pidnum", "gamma"]

paired = individual_04[
    keys + ["lower_bound"]
].merge(
    individual_06[
        keys + ["lower_bound"]
    ],
    on=keys,
    suffixes=("_04", "_06"),
    validate="one_to_one"
)

expected_pairs = 200 * 536 * 6

if len(paired) != expected_pairs:
    raise ValueError(
        f"Expected {expected_pairs} paired comparisons; "
        f"found {len(paired)}"
    )

paired["difference"] = (
    paired["lower_bound_06"] -
    paired["lower_bound_04"]
)

print("\nPaired comparisons:", len(paired))


# ------------------------------------------------------------
# Panel A: Boxplots of paired differences
# Panel B: Frequency of differences exceeding 100 days
# ------------------------------------------------------------

fig, axes = plt.subplots(
    1, 2,
    figsize=(10, 5.5),
    gridspec_kw={"width_ratios": [1.5, 1]}
)

box_data = [
    paired.loc[
        paired["gamma"] == gamma,
        "difference"
    ].to_numpy()
    for gamma in GAMMAS
]

axes[0].boxplot(
    box_data,
    tick_labels=[f"{g:g}" for g in GAMMAS],
    whis=(5, 95),
    showfliers=False,
    patch_artist=False
)

axes[0].axhline(
    0,
    color="black",
    linestyle="--",
    linewidth=1
)

axes[0].set_xlabel(r"Sensitivity parameter ($\Gamma$)")
axes[0].set_ylabel(
    r"Paired difference: $L(0.6)-L(0.4)$ (days)"
)

axes[0].set_title("(A) Individual-level paired differences")
axes[0].grid(axis="y", alpha=0.20)


# Panel B: Percentage of comparisons with |difference| > 100.

large_changes = (
    paired.assign(
        large_change=lambda d:
        d["difference"].abs() > 100
    )
    .groupby("gamma")["large_change"]
    .mean()
    .reindex(GAMMAS)
    * 100
)

axes[1].plot(
    GAMMAS,
    large_changes.to_numpy(),
    marker="o",
    linewidth=2,
    markersize=5
)

axes[1].set_xlabel(r"Sensitivity parameter ($\Gamma$)")
axes[1].set_ylabel(
    "Comparisons with |difference| > 100 days (%)"
)

axes[1].set_title("(B) Frequency of large changes")
axes[1].set_xticks(GAMMAS)
axes[1].grid(alpha=0.25)

fig.suptitle(
    "Individual-level sensitivity to the horizon-selection rule",
    fontsize=12,
    y=1.02
)

fig.tight_layout()

fig.savefig(
    FIGURES / "Figure5_ACTG175_Horizon_Individual_Sensitivity.pdf",
    bbox_inches="tight"
)

fig.savefig(
    FIGURES / "Figure5_ACTG175_Horizon_Individual_Sensitivity.png",
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# Final report
# ============================================================

print("\n" + "=" * 65)
print("HORIZON SENSITIVITY OUTPUTS GENERATED SUCCESSFULLY")
print("=" * 65)

for filename in [
    "Figure3_ACTG175_Horizon_Sensitivity.pdf",
    "Figure3_ACTG175_Horizon_Sensitivity.png",
    "Figure5_ACTG175_Horizon_Individual_Sensitivity.pdf",
    "Figure5_ACTG175_Horizon_Individual_Sensitivity.png"
]:
    print(FIGURES / filename)

print(csv_path)
print(tex_path)

print("\nThresholds:", THRESHOLDS)
print("Gamma values:", GAMMAS)
print("Paired comparisons per Gamma:", 200 * 536)
print("Total paired comparisons:", len(paired))
