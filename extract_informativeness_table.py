from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path.cwd()
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

FILES = {
    "DGP1": OUT / "coverage_simulation/replicate_results.csv",
    "DGP2": OUT / "dgp2_coverage_simulation/replicate_results.csv",
}

SCENARIOS = ["independent", "moderate", "strong"]
GAMMAS = [1.0, 2.0, 4.0]
N_CAL = [500, 2000]

records = []

# ------------------------------------------------------------
# Extract replicate-level informativeness measures
# ------------------------------------------------------------
for dgp, path in FILES.items():

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    required = [
        "scenario", "n_cal", "replicate", "gamma",
        "procedure", "relative_mean_bound", "zero_fraction",
        "status"
    ]

    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"{dgp}: missing columns {missing}")

    df = df[
        (df["procedure"] == "exact_G")
        & df["scenario"].isin(SCENARIOS)
        & df["n_cal"].isin(N_CAL)
        & df["gamma"].isin(GAMMAS)
    ].copy()

    if not df["status"].isin(["success", "ok"]).all():
        raise ValueError(f"{dgp}: unsuccessful simulation records.")

    if df.duplicated(
        ["scenario", "n_cal", "replicate", "gamma"]
    ).any():
        raise ValueError(f"{dgp}: duplicate replicate records.")

    for scenario in SCENARIOS:
        for n_cal in N_CAL:
            for gamma in GAMMAS:

                sub = df[
                    (df["scenario"] == scenario)
                    & (df["n_cal"] == n_cal)
                    & (df["gamma"] == gamma)
                ]

                if len(sub) != 500:
                    raise ValueError(
                        f"{dgp}, {scenario}, n_cal={n_cal}, "
                        f"Gamma={gamma}: expected 500 replicates, "
                        f"found {len(sub)}"
                    )

                records.append({
                    "DGP": dgp,
                    "scenario": scenario,
                    "n_cal": n_cal,
                    "gamma": gamma,
                    "n_replicates": len(sub),
                    "relative_mean_bound": sub[
                        "relative_mean_bound"
                    ].mean(),
                    "zero_fraction": sub["zero_fraction"].mean()
                })

detail = pd.DataFrame(records)

# Save detailed results.
detail.to_csv(
    OUT / "informativeness_table_detailed.csv",
    index=False
)

# ------------------------------------------------------------
# Summarise relative mean lower-bound length
# ------------------------------------------------------------
relative = (
    detail.groupby(["DGP", "scenario", "gamma"])
    ["relative_mean_bound"]
    .agg(["min", "max"])
    .reset_index()
)

print("\n" + "=" * 75)
print("RELATIVE MEAN LOWER-BOUND LENGTH")
print("Ranges across n_cal = 500 and 2,000")
print("=" * 75)

print(relative.round(5).to_string(index=False))

# Also print separate calibration sample-size values.
print("\nSEPARATE CALIBRATION SAMPLE-SIZE RESULTS")
print(
    detail.pivot_table(
        index=["DGP", "scenario", "gamma"],
        columns="n_cal",
        values="relative_mean_bound"
    ).round(5).to_string()
)

# ------------------------------------------------------------
# Zero-bound frequency at Gamma = 4, strong censoring
# ------------------------------------------------------------
zero = detail[
    (detail["scenario"] == "strong")
    & (detail["gamma"] == 4.0)
].copy()

zero["zero_percent"] = zero["zero_fraction"] * 100

print("\n" + "=" * 75)
print("ZERO-BOUND FREQUENCY: STRONG CENSORING, GAMMA = 4")
print("=" * 75)

print(
    zero[
        ["DGP", "n_cal", "n_replicates", "zero_percent"]
    ].round(4).to_string(index=False)
)

zero_summary = (
    zero.groupby("DGP")["zero_percent"]
    .agg(["min", "max", "mean"])
)

print("\nRANGES ACROSS CALIBRATION SAMPLE SIZES (%)")
print(zero_summary.round(4).to_string())

# ------------------------------------------------------------
# Generate LaTeX table
# ------------------------------------------------------------
lines = [
    r"\begin{table}[htbp]",
    r"\centering",
    r"\caption{Relative mean lower-bound length and zero-bound frequency",
    r"at selected sensitivity parameters. Relative mean bound length",
    r"is the ratio of the mean estimated lower bound to the mean oracle",
    r"lower bound. Values are ranges across calibration sample sizes",
    r"of 500 and 2,000, based on 500 simulation replicates per setting.}",
    r"\label{tab:simulation_informativeness}",
    r"\begin{tabular}{llccc}",
    r"\toprule",
    r"DGP & Censoring scenario & $\Gamma=1$ & $\Gamma=2$ & $\Gamma=4$ \\",
    r"\midrule",
    r"\multicolumn{5}{l}{\textit{Relative mean lower-bound length}}\\",
    r"\midrule",
]

for dgp in ["DGP1", "DGP2"]:
    for scenario in SCENARIOS:

        row = relative[
            (relative["DGP"] == dgp)
            & (relative["scenario"] == scenario)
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
    r"\midrule",
    r"\multicolumn{5}{l}{\textit{Zero-bound frequency at $\Gamma=4$}}\\",
    r"\midrule",
]

for dgp in ["DGP1", "DGP2"]:
    item = zero_summary.loc[dgp]

    lines.append(
        f"{dgp} & Strong & -- & -- & "
        f"{item['min']:.2f}--{item['max']:.2f}\\%"
        + r" \\"
    )

lines += [
    r"\bottomrule",
    r"\end{tabular}",
    r"\end{table}",
]

tex_path = OUT / "simulation_informativeness_table.tex"
tex_path.write_text("\n".join(lines) + "\n")

print("\n" + "=" * 75)
print("GENERATED LATEX TABLE")
print("=" * 75)
print("\n".join(lines))

print("\nFILES SAVED:")
print(OUT / "informativeness_table_detailed.csv")
print(tex_path)
