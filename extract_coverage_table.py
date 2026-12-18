from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

FILES = {
    "DGP1": ROOT / "results/coverage_simulation/replicate_results.csv",
    "DGP2": ROOT / "results/dgp2_coverage_simulation/replicate_results.csv",
}

SCENARIOS = ["independent", "moderate", "strong"]
GAMMAS = [1.0, 2.0, 4.0]
N_CAL = [500, 2000]

results = []

for dgp, path in FILES.items():
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    df = df[
        (df["procedure"] == "exact_G")
        & (df["gamma"].isin(GAMMAS))
        & (df["n_cal"].isin(N_CAL))
        & (df["scenario"].isin(SCENARIOS))
    ].copy()

    if not df["status"].isin(["success", "ok"]).all():
        raise ValueError(f"{dgp}: unsuccessful simulation records found.")

    for scenario in SCENARIOS:
        for n_cal in N_CAL:
            for gamma in GAMMAS:

                subset = df[
                    (df["scenario"] == scenario)
                    & (df["n_cal"] == n_cal)
                    & (df["gamma"] == gamma)
                ]

                if len(subset) != 500:
                    raise ValueError(
                        f"{dgp}, {scenario}, n_cal={n_cal}, "
                        f"Gamma={gamma}: expected 500 replicates, "
                        f"found {len(subset)}"
                    )

                coverage = subset["coverage"].mean()

                # Convert proportions to percentages if necessary.
                if coverage <= 1:
                    coverage *= 100

                results.append({
                    "DGP": dgp,
                    "scenario": scenario,
                    "n_cal": n_cal,
                    "gamma": gamma,
                    "n_replicates": len(subset),
                    "coverage_percent": coverage
                })

detail = pd.DataFrame(results)

# Save detailed results.
detail_path = ROOT / "results" / "coverage_table_detailed.csv"
detail.to_csv(detail_path, index=False)

# Calculate ranges across calibration sample sizes.
summary = (
    detail.groupby(["DGP", "scenario", "gamma"])
    ["coverage_percent"]
    .agg(["min", "max"])
    .reset_index()
)

print("\nDETAILED COVERAGE RESULTS (%)")
print(
    detail.pivot_table(
        index=["DGP", "scenario", "gamma"],
        columns="n_cal",
        values="coverage_percent"
    ).round(4).to_string()
)

print("\nRANGES ACROSS CALIBRATION SAMPLE SIZES (%)")
print(summary.round(4).to_string(index=False))

# Generate LaTeX table.
lines = [
    r"\begin{table}[htbp]",
    r"\centering",
    r"\caption{Empirical coverage (\%) of the exact-reference procedure",
    r"at common sensitivity parameters in DGP1 and DGP2. Values represent",
    r"the range of mean coverage across calibration sample sizes of 500",
    r"and 2,000, based on 500 simulation replicates per setting.}",
    r"\label{tab:simulation_coverage}",
    r"\begin{tabular}{llccc}",
    r"\toprule",
    r"DGP & Censoring scenario & $\Gamma=1$ & $\Gamma=2$ & $\Gamma=4$ \\",
    r"\midrule",
]

for dgp in ["DGP1", "DGP2"]:
    for scenario in SCENARIOS:
        row = summary[
            (summary["DGP"] == dgp)
            & (summary["scenario"] == scenario)
        ]

        values = []
        for gamma in GAMMAS:
            item = row[row["gamma"] == gamma].iloc[0]
            values.append(
                f"{item['min']:.2f}--{item['max']:.2f}"
            )

        lines.append(
            f"{dgp} & {scenario.capitalize()} & "
            + " & ".join(values)
            + r" \\"
        )

    if dgp == "DGP1":
        lines.append(r"\midrule")

lines += [
    r"\bottomrule",
    r"\end{tabular}",
    r"\end{table}",
]

tex_path = ROOT / "results" / "simulation_coverage_table.tex"
tex_path.write_text("\n".join(lines) + "\n")

print("\n\nLATEX TABLE")
print("\n".join(lines))

print("\nFiles saved:")
print(detail_path)
print(tex_path)
