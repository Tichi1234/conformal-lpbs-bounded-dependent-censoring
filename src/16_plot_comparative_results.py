from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "comparative"
FIG = ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

FILES = {
    "DGP1": ROOT / "results/coverage_simulation/replicate_results.csv",
    "DGP2": ROOT / "results/dgp2_coverage_simulation/replicate_results.csv",
}
SCENARIOS = ["independent", "moderate", "strong"]
N_CAL_VALUES = [500, 2000]
GAMMAS = [1.0, 2.0, 4.0]
PROCEDURES = ["exact_G", "estimated_G"]

# ------------------------------------------------------------
# Load and validate the common-Gamma data
# ------------------------------------------------------------
data = {}

for dgp, path in FILES.items():
    df = pd.read_csv(path)
    df = df[
        df["procedure"].isin(PROCEDURES)
        & df["gamma"].isin(GAMMAS)
    ].copy()

    keys = ["scenario", "n_cal", "replicate", "gamma"]
    counts = df.groupby(keys)["procedure"].nunique()

    if len(df) != 18000:
        raise ValueError(f"{dgp}: expected 18,000 rows; found {len(df)}")
    if not (counts == 2).all():
        raise ValueError(f"{dgp}: incomplete exact/estimated pairs")
    if df.duplicated(keys + ["procedure"]).any():
        raise ValueError(f"{dgp}: duplicate procedure records")
    if not (df["status"].isin(["success", "ok"])).all():
        raise ValueError(f"{dgp}: unsuccessful records detected")

    data[dgp] = df

print("Validated both datasets: 9,000 complete pairs per DGP.")

# ------------------------------------------------------------
# Figure 4: Coverage versus Gamma, comparing both DGPs
# ------------------------------------------------------------
fig, axes = plt.subplots(3, 2, figsize=(14, 13), sharex=True, sharey=True)

styles = {
    ("DGP1", "exact_G"): ("-", "o"),
    ("DGP1", "estimated_G"): ("--", "s"),
    ("DGP2", "exact_G"): ("-.", "^"),
    ("DGP2", "estimated_G"): (":", "D"),
}

for i, scenario in enumerate(SCENARIOS):
    for j, n_cal in enumerate(N_CAL_VALUES):
        ax = axes[i, j]

        for dgp in ["DGP1", "DGP2"]:
            subset = data[dgp].query(
                "scenario == @scenario and n_cal == @n_cal"
            )

            for procedure in PROCEDURES:
                part = subset[subset["procedure"] == procedure]
                summary = (
                    part.groupby("gamma")["coverage"]
                    .agg(["mean", "std", "count"])
                    .reindex(GAMMAS)
                )
                se = summary["std"] / np.sqrt(summary["count"])
                ci = 1.96 * se

                linestyle, marker = styles[(dgp, procedure)]
                ax.errorbar(
                    summary.index,
                    summary["mean"],
                    yerr=ci,
                    linestyle=linestyle,
                    marker=marker,
                    capsize=3,
                    linewidth=1.6,
                    markersize=5,
                    label=f"{dgp} {procedure}",
                )

        ax.axhline(0.90, color="black", linestyle="--", linewidth=1)
        ax.set_title(f"{scenario.capitalize()}, n_cal={n_cal}")
        ax.set_xticks(GAMMAS)
        ax.grid(alpha=0.25)

        if j == 0:
            ax.set_ylabel("Empirical coverage")
        if i == 2:
            ax.set_xlabel(r"Sensitivity parameter ($\Gamma$)")

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
fig.suptitle(
    "Coverage under common sensitivity parameters: DGP1 versus DGP2",
    y=1.02,
)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(FIG / "Comparative_Figure4_coverage.pdf", bbox_inches="tight")
fig.savefig(FIG / "Comparative_Figure4_coverage.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------
# Figure 5: Coverage-informativeness trade-off
# ------------------------------------------------------------
fig, axes = plt.subplots(3, 2, figsize=(14, 13), sharex=False, sharey=True)

for i, scenario in enumerate(SCENARIOS):
    for j, n_cal in enumerate(N_CAL_VALUES):
        ax = axes[i, j]

        for dgp in ["DGP1", "DGP2"]:
            subset = data[dgp].query(
                "scenario == @scenario and n_cal == @n_cal"
            )

            for procedure in PROCEDURES:
                part = subset[subset["procedure"] == procedure]
                summary = (
                    part.groupby("gamma")
                    .agg(
                        coverage=("coverage", "mean"),
                        relative_bound=("relative_mean_bound", "mean"),
                    )
                    .reindex(GAMMAS)

                )
                linestyle, marker = styles[(dgp, procedure)]
                ax.plot(
                    summary["relative_bound"],
                    summary["coverage"],
                    linestyle=linestyle,
                    marker=marker,
                    linewidth=1.6,
                    markersize=5,
                    label=f"{dgp} {procedure}",
                )

                # Label the Gamma=1, 2, and 4 points.
                for gamma, row in summary.iterrows():
                    ax.annotate(
                        f"{gamma:g}",
                        (row["relative_bound"], row["coverage"]),
                        xytext=(4, 4),
                        textcoords="offset points",
                        fontsize=7,
                    )

        ax.axhline(0.90, color="black", linestyle="--", linewidth=1)
        ax.set_title(f"{scenario.capitalize()}, n_cal={n_cal}")
        ax.grid(alpha=0.25)

        if j == 0:
            ax.set_ylabel("Empirical coverage")
        if i == 2:
            ax.set_xlabel("Mean bound / mean oracle bound")

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
fig.suptitle(
    "Coverage-informativeness trade-off at common sensitivity parameters",
    y=1.02,
)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(FIG / "Comparative_Figure5_coverage_informativeness.pdf", bbox_inches="tight")
fig.savefig(FIG / "Comparative_Figure5_coverage_informativeness.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------
# Paired differences: estimated_G minus exact_G within each DGP
# ------------------------------------------------------------
paired_summaries = []

for dgp, df in data.items():
    keys = ["scenario", "n_cal", "replicate", "gamma"]

    exact = (
        df[df["procedure"] == "exact_G"]
        [keys + ["coverage", "relative_mean_bound"]]
        .rename(columns={
            "coverage": "coverage_exact",
            "relative_mean_bound": "relative_bound_exact",
        })
    )

    estimated = (
        df[df["procedure"] == "estimated_G"]
        [keys + ["coverage", "relative_mean_bound"]]
        .rename(columns={
            "coverage": "coverage_estimated",
            "relative_mean_bound": "relative_bound_estimated",
        })
    )

    paired = exact.merge(estimated, on=keys, how="inner", validate="one_to_one")

    if len(paired) != 9000:
        raise ValueError(f"{dgp}: expected 9,000 paired records; found {len(paired)}")

    paired["dgp"] = dgp
    paired["coverage_difference"] = (
        paired["coverage_estimated"] - paired["coverage_exact"]
    )
    paired["relative_bound_difference"] = (
        paired["relative_bound_estimated"] - paired["relative_bound_exact"]
    )

    for (scenario, n_cal, gamma), group in paired.groupby(
        ["scenario", "n_cal", "gamma"]
    ):
        for metric in ["coverage_difference", "relative_bound_difference"]:
            values = group[metric].dropna()
            n = len(values)
            mean = values.mean()
            se = values.std(ddof=1) / np.sqrt(n)
            critical = t.ppf(0.975, df=n - 1)

            paired_summaries.append({
                "dgp": dgp,
                "scenario": scenario,
                "n_cal": n_cal,
                "gamma": gamma,
                "metric": metric,
                "n_pairs": n,
                "mean_difference": mean,
                "se_difference": se,
                "ci_lower": mean - critical * se,
                "ci_upper": mean + critical * se,
            })

paired_summary = pd.DataFrame(paired_summaries)
paired_summary.to_csv(OUT / "paired_reference_differences.csv", index=False)

# ------------------------------------------------------------
# Figure 6A: Paired coverage differences
# ------------------------------------------------------------
def plot_paired_difference(metric, filename, ylabel, title):
    fig, axes = plt.subplots(3, 2, figsize=(14, 13), sharex=True)

    markers = {"DGP1": "o", "DGP2": "s"}
    linestyles = {"DGP1": "-", "DGP2": "--"}

    for i, scenario in enumerate(SCENARIOS):
        for j, n_cal in enumerate(N_CAL_VALUES):
            ax = axes[i, j]

            for dgp in ["DGP1", "DGP2"]:
                part = paired_summary[
                    (paired_summary["dgp"] == dgp)
                    & (paired_summary["scenario"] == scenario)
                    & (paired_summary["n_cal"] == n_cal)
                    & (paired_summary["metric"] == metric)
                ].sort_values("gamma")

                y = part["mean_difference"].to_numpy()
                lower = y - part["ci_lower"].to_numpy()
                upper = part["ci_upper"].to_numpy() - y

                ax.errorbar(
                    part["gamma"],
                    y,
                    yerr=np.vstack([lower, upper]),
                    marker=markers[dgp],
                    linestyle=linestyles[dgp],
                    capsize=3,
                    linewidth=1.6,
                    markersize=5,
                    label=dgp,
                )

            ax.axhline(0, color="black", linestyle="--", linewidth=1)
            ax.set_title(f"{scenario.capitalize()}, n_cal={n_cal}")
            ax.set_xticks(GAMMAS)
            ax.grid(alpha=0.25)

            if j == 0:
                ax.set_ylabel(ylabel)
            if i == 2:
                ax.set_xlabel(r"Sensitivity parameter ($\Gamma$)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.suptitle(title, y=1.02)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG / filename, bbox_inches="tight")
    fig.savefig(FIG / filename.replace(".pdf", ".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


plot_paired_difference(
    "coverage_difference",
    "Comparative_Figure6A_paired_coverage_difference.pdf",
    "Paired coverage difference (estimated_G − exact_G)",
    "Paired effect of estimating the censoring reference: coverage",
)

# ------------------------------------------------------------
# Figure 6B: Paired relative-bound differences
# ------------------------------------------------------------
plot_paired_difference(
    "relative_bound_difference",
    "Comparative_Figure6B_paired_relative_bound_difference.pdf",
    "Paired relative-bound difference (estimated_G − exact_G)",
    "Paired effect of estimating the censoring reference: relative bound length",
)

print("\nCreated comparative figures:")
for name in [
    "Comparative_Figure4_coverage",
    "Comparative_Figure5_coverage_informativeness",
    "Comparative_Figure6A_paired_coverage_difference",
    "Comparative_Figure6B_paired_relative_bound_difference",
]:
    print(f"  {FIG / (name + '.pdf')}")

print(f"\nPaired-difference summary: {OUT / 'paired_reference_differences.csv'}")
print("\nAll comparative plots completed.")
