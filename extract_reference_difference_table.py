from pathlib import Path
import pandas as pd

ROOT = Path.cwd()
path = ROOT / "results/comparative/paired_reference_differences.csv"

if not path.exists():
    raise FileNotFoundError(
        f"{path} not found. Run src/16_plot_comparative_results.py first."
    )

df = pd.read_csv(path)

required = {
    "dgp", "scenario", "n_cal", "gamma",
    "metric", "n_pairs", "mean_difference",
    "ci_lower", "ci_upper"
}

missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing columns: {missing}")

# Restrict to strong informative censoring.
df = df[
    (df["scenario"] == "strong")
    & (df["n_cal"].isin([500, 2000]))
    & (df["gamma"].isin([1.0, 2.0, 4.0]))
].copy()

# Validate all six combinations for both metrics and sample sizes.
for dgp in ["DGP1", "DGP2"]:
    for gamma in [1.0, 2.0, 4.0]:
        for n_cal in [500, 2000]:
            for metric in [
                "coverage_difference",
                "relative_bound_difference"
            ]:
                sub = df[
                    (df["dgp"] == dgp)
                    & (df["gamma"] == gamma)
                    & (df["n_cal"] == n_cal)
                    & (df["metric"] == metric)
                ]

                if len(sub) != 1:
                    raise ValueError(
                        f"Expected one record: {dgp}, Gamma={gamma}, "
                        f"n_cal={n_cal}, {metric}; found {len(sub)}"
                    )

                if sub["n_pairs"].iloc[0] != 500:
                    raise ValueError(
                        f"Expected 500 pairs: {dgp}, Gamma={gamma}, "
                        f"n_cal={n_cal}, {metric}"
                    )

# Print detailed results.
print("\nDETAILED PAIRED DIFFERENCES")
print("Coverage in percentage points; relative bounds on oracle scale")

for dgp in ["DGP1", "DGP2"]:
    for gamma in [1.0, 2.0, 4.0]:
        print(f"\n{dgp}, Gamma={gamma:g}")

        for n_cal in [500, 2000]:
            print(f"\n  Calibration n = {n_cal}")

            for metric in [
                "coverage_difference",
                "relative_bound_difference"
            ]:
                row = df[
                    (df["dgp"] == dgp)
                    & (df["gamma"] == gamma)
                    & (df["n_cal"] == n_cal)
                    & (df["metric"] == metric)
                ].iloc[0]

                multiplier = 100 if metric == "coverage_difference" else 1

                print(
                    f"  {metric}: "
                    f"mean={row['mean_difference']*multiplier:.6f}, "
                    f"95% CI=[{row['ci_lower']*multiplier:.6f}, "
                    f"{row['ci_upper']*multiplier:.6f}]"
                )

# Calculate ranges across calibration sample sizes.
print("\n\nRANGES ACROSS CALIBRATION SAMPLE SIZES")

summary = []

for dgp in ["DGP1", "DGP2"]:
    for gamma in [1.0, 2.0, 4.0]:

        row = {
            "DGP": dgp,
            "Gamma": gamma
        }

        for metric, label, multiplier in [
            ("coverage_difference", "coverage_pp", 100),
            ("relative_bound_difference", "relative_bound", 1)
        ]:
            sub = df[
                (df["dgp"] == dgp)
                & (df["gamma"] == gamma)
                & (df["metric"] == metric)
            ]

            values = sub["mean_difference"] * multiplier

            row[label + "_min"] = values.min()
            row[label + "_max"] = values.max()

        summary.append(row)

summary = pd.DataFrame(summary)
print(summary.round(6).to_string(index=False))

# Save results.
out = ROOT / "results" / "reference_difference_table_detailed.csv"
summary.to_csv(out, index=False)

# Generate LaTeX.
lines = [
    r"\begin{table}[htbp]",
    r"\centering",
    r"\caption{Paired differences between the estimated-reference",
    r"and exact-reference procedures under strong informative censoring.",
    r"Coverage differences are expressed in percentage points and",
    r"relative-bound differences on the oracle-bound scale. Values",
    r"are ranges of mean paired differences across calibration sample",
    r"sizes of 500 and 2,000, based on 500 paired replicates per setting.}",
    r"\label{tab:simulation_reference_differences}",
    r"\begin{tabular}{lccc}",
    r"\toprule",
    r"DGP & $\Gamma$ & Coverage difference",
    r"& Relative-bound difference \\",
    r"\midrule",
]

for dgp in ["DGP1", "DGP2"]:
    for gamma in [1.0, 2.0, 4.0]:
        r = summary[
            (summary["DGP"] == dgp)
            & (summary["Gamma"] == gamma)
        ].iloc[0]

        coverage = (
            f"{r['coverage_pp_min']:+.3f} to "
            f"{r['coverage_pp_max']:+.3f}"
        )

        bound = (
            f"{r['relative_bound_min']:+.5f} to "
            f"{r['relative_bound_max']:+.5f}"
        )

        lines.append(
            f"{dgp} & {gamma:g} & {coverage} & {bound} " + r"\\"
        )

    if dgp == "DGP1":
        lines.append(r"\midrule")

lines += [
    r"\bottomrule",
    r"\end{tabular}",
    r"\end{table}"
]

tex = ROOT / "results" / "simulation_reference_differences_table.tex"
tex.write_text("\n".join(lines) + "\n")

print("\n\nGENERATED LATEX TABLE")
print("\n".join(lines))

print("\nFILES SAVED:")
print(out)
print(tex)
