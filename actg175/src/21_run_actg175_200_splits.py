
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

from lifelines import CoxPHFitter, LogNormalAFTFitter
from prediction_procedures import algorithm1_lower_bounds


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data/ACTG175_model_input.csv"
SPLIT_FILE = ROOT / "data/split_assignments.csv"
OUT = ROOT / "results"

GAMMAS = [1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
ALPHA = 0.10
HORIZON_THRESHOLD = 0.50
N_HORIZON_GRID = 181

FEATURE_EXCLUSIONS = ["pidnum", "days", "event", "arms"]


# ------------------------------------------------------------
# Censoring survival functions
# ------------------------------------------------------------

def baseline_hazard_left(hazard_times, hazard_values, t):
    t = np.asarray(t, dtype=float)

    idx = np.searchsorted(
        hazard_times, t, side="left"
    ) - 1

    result = np.zeros(t.shape, dtype=float)
    valid = idx >= 0
    result[valid] = hazard_values[idx[valid]]

    return result


def censoring_survival(cox, features, hazard_times,
                       hazard_values, t, frame):

    risk = cox.predict_partial_hazard(
        frame[features]
    ).to_numpy()

    H = baseline_hazard_left(
        hazard_times,
        hazard_values,
        t
    )

    return np.exp(-H * risk)


# ------------------------------------------------------------
# Fit one split
# ------------------------------------------------------------

def fit_one_split(data, split_data, split_number, horizon_threshold):

    d = data.merge(
        split_data[["pidnum", "partition"]],
        on="pidnum",
        validate="one_to_one"
    )

    features = [
        c for c in data.columns
        if c not in FEATURE_EXCLUSIONS
    ]

    train = d[d.partition == "train"].copy()
    cal = d[d.partition == "calibration"].copy()
    test = d[d.partition == "test"].copy()

    if (len(train), len(cal), len(test)) != (1069, 534, 536):
        raise ValueError(
            f"Unexpected partition sizes in split {split_number}"
        )

    # Standardise using training data only.
    means = train[features].mean()
    scales = train[features].std(ddof=0).replace(0, 1)

    for frame in [train, cal, test]:
        frame.loc[:, features] = (
            frame[features] - means
        ) / scales

    # Log-normal event-time AFT model.
    aft = LogNormalAFTFitter()

    aft.fit(
        train[["days", "event"] + features],
        duration_col="days",
        event_col="event",
        formula=" + ".join(features)
    )

    m_cal = aft.predict_percentile(
        cal[features], p=0.90
    ).to_numpy()

    m_test = aft.predict_percentile(
        test[features], p=0.90
    ).to_numpy()

    # Cox censoring reference model.
    cox_train = train[["days"] + features].copy()
    cox_train["censor_event"] = (
        1 - train["event"].to_numpy()
    )

    cox = CoxPHFitter(penalizer=0.01)

    cox.fit(
        cox_train,
        duration_col="days",
        event_col="censor_event"
    )

    baseline = cox.baseline_cumulative_hazard_.iloc[:, 0]

    hazard_times = baseline.index.to_numpy(dtype=float)
    hazard_values = baseline.to_numpy(dtype=float)

    # Training-only horizon selection.
    grid = np.quantile(
        train["days"],
        np.linspace(0.05, 0.95, N_HORIZON_GRID)
    )

    risk_train = cox.predict_partial_hazard(
        train[features]
    ).to_numpy()

    valid_tau = []

    for candidate in grid:
        H = baseline_hazard_left(
            hazard_times,
            hazard_values,
            np.array([candidate])
        )[0]

        G_train = np.exp(-H * risk_train)

        if np.quantile(G_train, 0.10) >= horizon_threshold:
            valid_tau.append(candidate)

    tau = max(valid_tau) if valid_tau else grid[0]

    # Eligible calibration observations.
    eligible = (
        (cal["event"].to_numpy() == 1)
        | (cal["days"].to_numpy() >= tau)
    )

    cal = cal.loc[eligible].copy()
    m_cal = m_cal[eligible]

    Tbar_cal = np.minimum(
        cal["days"].to_numpy(), tau
    )

    scores = m_cal - Tbar_cal

    G_cal = censoring_survival(
        cox, features, hazard_times, hazard_values,
        Tbar_cal, cal
    )

    G_test = censoring_survival(
        cox, features, hazard_times, hazard_values,
        np.full(len(test), tau), test
    )

    # Sensitivity-robust conformal calibration.
    records = []

    for gamma in GAMMAS:

        bounds, thresholds = algorithm1_lower_bounds(
            calibration_scores=scores,
            G_calibration=G_cal,
            G_test=G_test,
            predicted_test=m_test,
            tau=tau,
            alpha=ALPHA,
            gamma=gamma
        )

        result = pd.DataFrame({
            "split": split_number,
            "pidnum": test["pidnum"].to_numpy(),
            "gamma": gamma,
            "predicted_quantile": m_test,
            "threshold": thresholds,
            "lower_bound": bounds,
            "tau": tau,
            "G_test": G_test,
            "n_calibration": len(cal)
        })

        records.append(result)

    return pd.concat(records, ignore_index=True)


# ------------------------------------------------------------
# Aggregate split-level results
# ------------------------------------------------------------

def summarise_results(individual):

    summaries = []
    diagnostics = []

    for split, d in individual.groupby("split"):

        split_wide = d.pivot(
            index="pidnum",
            columns="gamma",
            values="lower_bound"
        ).reindex(columns=GAMMAS)

        if split_wide.isna().any().any():
            raise ValueError(
                f"Incomplete sensitivity results in split {split}"
            )

        if (
            split_wide.diff(axis=1).iloc[:, 1:] > 1e-8
        ).any().any():
            raise ValueError(
                f"Monotonicity violation in split {split}"
            )

        for gamma in GAMMAS:

            bounds = split_wide[gamma].to_numpy()
            rows = d[d.gamma == gamma]

            summaries.append({
                "split": split,
                "gamma": gamma,
                "tau": rows["tau"].iloc[0],
                "n_calibration": rows["n_calibration"].iloc[0],
                "n_test": len(bounds),
                "median_bound": np.median(bounds),
                "mean_bound": np.mean(bounds),
                "q10_bound": np.quantile(bounds, 0.10),
                "q25_bound": np.quantile(bounds, 0.25),
                "q75_bound": np.quantile(bounds, 0.75),
                "q90_bound": np.quantile(bounds, 0.90),
                "zero_fraction": np.mean(bounds == 0),
                "positive_fraction": np.mean(bounds > 0),
                "infinite_threshold_fraction": np.mean(
                    np.isinf(rows["threshold"])
                )
            })

        b1 = split_wide[1.0].to_numpy()
        b6 = split_wide[6.0].to_numpy()

        positive = b1 > 0

        relative_reduction = (
            (b1[positive] - b6[positive]) / b1[positive]
            if positive.any() else np.array([np.nan])
        )

        diagnostics.append({
            "split": split,
            "median_bound_gamma1": np.median(b1),
            "median_bound_gamma6": np.median(b6),
            "median_absolute_reduction": np.median(
                np.abs(b1 - b6)
            ),
            "median_relative_reduction": np.nanmedian(
                relative_reduction
            ),
            "zero_gamma1": np.mean(b1 == 0),
            "zero_gamma6": np.mean(b6 == 0),
            "became_zero": np.mean((b1 > 0) & (b6 == 0)),
            "unchanged": np.mean(
                np.isclose(b1, b6, rtol=0, atol=1e-10)
            )
        })

    return (
        pd.DataFrame(summaries),
        pd.DataFrame(diagnostics)
    )


# ------------------------------------------------------------
# Main execution
# ------------------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--splits",
        type=int,
        default=200,
        help="Number of initial splits to run (default: 200)."
    )

    parser.add_argument(
        "--threshold",
        type=float,
        choices=[0.4, 0.5, 0.6],
        default=0.5,
        help="Horizon-selection threshold (default: 0.5)."
    )

    args = parser.parse_args()

    if not 1 <= args.splits <= 200:
        raise ValueError("--splits must be between 1 and 200.")

    data = pd.read_csv(DATA_FILE)
    assignments = pd.read_csv(SPLIT_FILE)

    OUT.mkdir(parents=True, exist_ok=True)

    all_results = []

    for split_number in range(args.splits):

        print(
            f"\nProcessing split {split_number + 1}/{args.splits}",
            flush=True
        )

        split_data = assignments[
            assignments["split"] == split_number
        ]

        if len(split_data) != len(data):
            raise ValueError(
                f"Incomplete split assignment: {split_number}"
            )

        result = fit_one_split(
            data, split_data, split_number, args.threshold
        )

        result["G_threshold"] = args.threshold

        all_results.append(result)

        print(
            f"  tau={result['tau'].iloc[0]:.2f}; "
            f"eligible calibration={result['n_calibration'].iloc[0]}; "
            f"test={result['pidnum'].nunique()}",
            flush=True
        )

    individual = pd.concat(all_results, ignore_index=True)

    summary, diagnostics = summarise_results(individual)

    # Separate filenames preserve the original results.
    suffix = f"c{int(args.threshold * 10):02d}"

    individual.to_csv(
        OUT / f"actg175_individual_bounds_{suffix}.csv",
        index=False
    )

    summary.to_csv(
        OUT / f"actg175_bounds_{suffix}.csv",
        index=False
    )

    diagnostics.to_csv(
        OUT / f"actg175_diagnostics_{suffix}.csv",
        index=False
    )

    print("\nReconstruction completed.")
    print("Splits:", individual["split"].nunique())
    print("Individual records:", len(individual))
    print("Aggregate records:", len(summary))
    print("Diagnostics:", len(diagnostics))

    print("\nSaved reconstructed results in:", OUT)


if __name__ == "__main__":
    main()
