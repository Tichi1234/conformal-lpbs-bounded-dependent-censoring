import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.special import ndtr, ndtri, log_ndtr


# ------------------------------------------------------------
# Simulation configuration
# ------------------------------------------------------------

N_REPS = 500
N_TRAIN = 2000
N_TEST = 2000
N_CAL_VALUES = [500, 2000]

SCENARIOS = {
    "independent": 0.0,
    "moderate": np.log(3.0),
    "strong": np.log(10.0),
}

BASE_SEED = 20261203
ALPHA = 0.10

GAMMA_GRID = [1.0, 1.25, 1.5, 2.0, 3.0, 4.0]

N_X = 501
N_TIME = 800

OUT = Path("results/coverage_simulation")
OUT.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# Load numbered project scripts
# ------------------------------------------------------------

def load_module(name, filepath):
    spec = importlib.util.spec_from_file_location(name, filepath)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dgm = load_module("dgm", "src/01_generate_data.py")
reference = load_module("reference", "src/02_true_censoring_reference.py")
aft = load_module("aft", "src/03_fit_aft_select_tau.py")
prediction = load_module("prediction", "src/06_prediction_procedures.py")


# ------------------------------------------------------------
# Reference covariate grid
# ------------------------------------------------------------

def make_reference_profiles(n_x):
    eta_grid = np.linspace(-1.0, 1.5, n_x)
    X = np.zeros((n_x, 5))

    for j, eta in enumerate(eta_grid):
        if eta < 0:
            X[j, 1] = -eta
        elif eta <= 1:
            X[j, 0] = eta
        else:
            X[j, 0] = 1.0
            X[j, 2] = 2.0 * (eta - 1.0)

    X[:, 3:] = 0.5
    return eta_grid, X


ETA_GRID, X_REFERENCE = make_reference_profiles(N_X)


# ------------------------------------------------------------
# True reference surface and interpolation
# ------------------------------------------------------------

def make_reference_interpolator(theta, tau):
    result = reference.calculate_reference(
        X=X_REFERENCE,
        theta=theta,
        tau=tau,
        n_time=N_TIME,
    )

    interpolator = RegularGridInterpolator(
        (ETA_GRID, result["time"]),
        result["G0"],
        method="linear",
        bounds_error=True,
    )

    return result, interpolator


def evaluate_reference(interpolator, eta, time):
    eta = np.asarray(eta, dtype=float)
    time = np.asarray(time, dtype=float)

    points = np.column_stack([eta, time])
    return interpolator(points)


# ------------------------------------------------------------
# Oracle conditional 0.1 quantile of the event-time mixture
# ------------------------------------------------------------

def oracle_q10(eta):
    """
    Calculate the conditional 0.1 quantile of T given eta.

    The event-time distribution is a 50:50 mixture over U:
        log(T) | eta, U=0 ~ N(1.5 + eta, 0.4^2)
        log(T) | eta, U=1 ~ N(-0.5 + eta, 0.4^2)

    Uses vectorised bisection on the log-time scale.
    """
    eta = np.asarray(eta, dtype=float)

    mu0 = 1.5 + eta
    mu1 = -0.5 + eta
    sigma = 0.4

    lower = mu1 - 4.0 * sigma
    upper = mu1 + 4.0 * sigma

    for _ in range(70):
        midpoint = (lower + upper) / 2.0

        cdf = 0.5 * ndtr((midpoint - mu0) / sigma) + (
            0.5 * ndtr((midpoint - mu1) / sigma)
        )

        below = cdf < 0.1
        lower = np.where(below, midpoint, lower)
        upper = np.where(below, upper, midpoint)

    return np.exp((lower + upper) / 2.0)




# ------------------------------------------------------------
# Individual-specific estimated censoring survival probabilities
# ------------------------------------------------------------

def estimated_censoring_survival(fit, X, time):
    """
    Evaluate the fitted lognormal censoring survival model at
    individual-specific times.
    """
    X = np.asarray(X, dtype=float)
    time = np.asarray(time, dtype=float)

    mu = X @ fit["beta"]
    z = (np.log(time) - mu) / fit["sigma"]

    return np.exp(log_ndtr(-z))




# ------------------------------------------------------------
# One complete simulation replicate
# ------------------------------------------------------------

def run_one_replicate(
    scenario,
    theta,
    n_cal,
    replicate,
    seed,
):
    """
    Run one replicate and return 15 procedure-level result rows.

    Procedures:
      1. Naive split conformal.
      2. Algorithm 1 with estimated censoring reference.
      3. Algorithm 1 with exact censoring reference.
      4. Algorithm 1 with exact reference and replicate-specific
         true sensitivity parameter.
      5. Estimated-reference Algorithm 1 at Gamma=1, with
         calibration weights clipped at their 90th percentile.
    """

    rng = np.random.default_rng(seed)

    # Generate independent training, calibration and test samples.
    train = dgm.generate_data(N_TRAIN, theta, rng)
    cal = dgm.generate_data(n_cal, theta, rng)
    test = dgm.generate_data(N_TEST, theta, rng)

    # Fit event-time and censoring-time lognormal AFT models.
    event_fit = aft.fit_lognormal_aft(
        train,
        train["Delta"].to_numpy()
    )

    censor_fit = aft.fit_lognormal_aft(
        train,
        1 - train["Delta"].to_numpy()
    )

    if not event_fit["converged"]:
        raise RuntimeError(
            f"Event AFT model did not converge: {event_fit['message']}"
        )

    if not censor_fit["converged"]:
        raise RuntimeError(
            f"Censoring AFT model did not converge: {censor_fit['message']}"
        )

    # Select the truncation horizon using the training data.
    tau, tau_diagnostic = aft.select_horizon(train, censor_fit)

    eligible_rows = tau_diagnostic[
        np.isclose(tau_diagnostic["tau_candidate"], tau)
    ]

    eligible_fraction = float(
        eligible_rows["eligible_fraction"].iloc[0]
    )

    # Construct design matrices and fitted conditional event-time
    # 0.1 quantile estimates.
    X_cal = aft.design_matrix(cal)
    X_test = aft.design_matrix(test)

    m_cal = np.exp(
        X_cal @ event_fit["beta"]
        + event_fit["sigma"] * ndtri(ALPHA)
    )

    m_test = np.exp(
        X_test @ event_fit["beta"]
        + event_fit["sigma"] * ndtri(ALPHA)
    )

    # Truncate calibration outcomes and identify observed truncated
    # event times.
    Y_cal = cal["Y"].to_numpy(dtype=float)
    Delta_cal = cal["Delta"].to_numpy(dtype=int)

    T_bar = np.minimum(Y_cal, tau)

    bar_Delta = (
        (Delta_cal == 1)
        | (Y_cal >= tau)
    )

    scores_all = m_cal - T_bar
    scores = scores_all[bar_Delta]

    # Naive procedure uses all calibration individuals and the
    # untruncated observed follow-up times.
    naive_scores = m_cal - Y_cal

    naive_result = prediction.naive_split_conformal_lower_bounds(
        calibration_scores=naive_scores,
        m_test=m_test,
        alpha=ALPHA,
    )

    # Extract covariates and eta for the exact-reference calculations.
    eta_cal = cal["eta"].to_numpy(dtype=float)
    eta_test = test["eta"].to_numpy(dtype=float)

    X_cal_raw = cal[
        ["X1", "X2", "X3", "X4", "X5"]
    ].to_numpy(dtype=float)

    X_test_raw = test[
        ["X1", "X2", "X3", "X4", "X5"]
    ].to_numpy(dtype=float)

    # Estimated censoring survival probabilities at individual
    # calibration times and at the test-specific truncation horizon.
    G_hat_cal = estimated_censoring_survival(
        censor_fit,
        X_cal[bar_Delta],
        T_bar[bar_Delta],
    )

    G_hat_test = estimated_censoring_survival(
        censor_fit,
        X_test,
        np.full(N_TEST, tau),
    )

    # Construct the exact reference surface for this replicate.
    reference_result, G0_interpolator = make_reference_interpolator(
        theta,
        tau,
    )

    gamma_true = float(reference_result["gamma_true_grid"])

    G0_cal = evaluate_reference(
        G0_interpolator,
        eta_cal[bar_Delta],
        T_bar[bar_Delta],
    )

    G0_test = evaluate_reference(
        G0_interpolator,
        eta_test,
        np.full(N_TEST, tau),
    )

    # Check that all probabilities supplied to Algorithm 1 are valid.
    for name, values in [
        ("estimated calibration", G_hat_cal),
        ("estimated test", G_hat_test),
        ("exact calibration", G0_cal),
        ("exact test", G0_test),
    ]:
        if (
            np.any(~np.isfinite(values))
            or np.any(values <= 0)
            or np.any(values >= 1)
        ):
            raise RuntimeError(
                f"{name} censoring probabilities are outside (0, 1)."
            )

    # Common metadata for every procedure-level result.
    common = {
        "scenario": scenario,
        "theta": float(theta),
        "n_cal": int(n_cal),
        "replicate": int(replicate),
        "seed": int(seed),
        "tau": float(tau),
        "gamma_true": gamma_true,
        "eligible_fraction": eligible_fraction,
        "n_calibration": int(np.sum(bar_Delta)),
        "event_converged": bool(event_fit["converged"]),
        "censor_converged": bool(censor_fit["converged"]),
        "event_gradient_norm": float(event_fit["gradient_norm"]),
        "censor_gradient_norm": float(censor_fit["gradient_norm"]),
    }

    # Oracle benchmark: conditional 0.1 quantile of the true
    # event-time mixture, capped at the selected horizon.
    oracle_bound = np.minimum(
        oracle_q10(eta_test),
        tau,
    )

    oracle_mean = float(np.mean(oracle_bound))

    test_T = test["T"].to_numpy(dtype=float)

    rows = []

    def record_result(
        procedure_name,
        lower_bound,
        gamma_value=np.nan,
        n_clipped=0,
        clip_threshold=np.nan,
    ):
        lower_bound = np.asarray(lower_bound, dtype=float)

        if len(lower_bound) != N_TEST:
            raise RuntimeError(
                f"{procedure_name}: incorrect number of test bounds."
            )

        rows.append({
            **common,
            "procedure": procedure_name,
            "gamma": float(gamma_value),
            "coverage": float(np.mean(lower_bound <= test_T)),
            "mean_bound": float(np.mean(lower_bound)),
            "oracle_mean_bound": oracle_mean,
            "relative_mean_bound": (
                float(np.mean(lower_bound)) / oracle_mean
                if oracle_mean > 0 else np.nan
            ),
            "zero_fraction": float(np.mean(lower_bound == 0)),
            "n_clipped": int(n_clipped),
            "clip_threshold": float(clip_threshold),
            "status": "success",
        })

    # Procedure 1: naive split conformal.
    record_result(
        "naive",
        naive_result["lower_bound"],
        gamma_value=np.nan,
    )

    # Procedure 2: estimated censoring reference.
    for gamma in GAMMA_GRID:
        result = prediction.algorithm1_lower_bounds(
            scores=scores,
            G_cal=G_hat_cal,
            G_test_tau=G_hat_test,
            m_test=m_test,
            tau=tau,
            gamma=gamma,
            alpha=ALPHA,
            clip_calibration=False,
        )

        record_result(
            "estimated_G",
            result["lower_bound"],
            gamma_value=gamma,
        )

    # Procedure 3: exact censoring reference.
    for gamma in GAMMA_GRID:
        result = prediction.algorithm1_lower_bounds(
            scores=scores,
            G_cal=G0_cal,
            G_test_tau=G0_test,
            m_test=m_test,
            tau=tau,
            gamma=gamma,
            alpha=ALPHA,
            clip_calibration=False,
        )

        record_result(
            "exact_G",
            result["lower_bound"],
            gamma_value=gamma,
        )

    # Procedure 4: exact reference at the replicate-specific
    # true sensitivity parameter.
    result = prediction.algorithm1_lower_bounds(
        scores=scores,
        G_cal=G0_cal,
        G_test_tau=G0_test,
        m_test=m_test,
        tau=tau,
        gamma=gamma_true,
        alpha=ALPHA,
        clip_calibration=False,
    )

    record_result(
        "exact_G_true_gamma",
        result["lower_bound"],
        gamma_value=gamma_true,
    )

    # Procedure 5: estimated reference at Gamma=1, with calibration
    # weights clipped at their pooled 90th percentile.
    result = prediction.algorithm1_lower_bounds(
        scores=scores,
        G_cal=G_hat_cal,
        G_test_tau=G_hat_test,
        m_test=m_test,
        tau=tau,
        gamma=1.0,
        alpha=ALPHA,
        clip_calibration=True,
    )

    record_result(
        "estimated_G_clipped",
        result["lower_bound"],
        gamma_value=1.0,
        n_clipped=result["n_clipped"],
        clip_threshold=result["clip_threshold"],
    )

    if len(rows) != 15:
        raise RuntimeError(
            f"Expected 15 procedure rows, obtained {len(rows)}."
        )

    return rows




# ------------------------------------------------------------
# Full simulation experiment
# ------------------------------------------------------------

def append_rows(rows, filepath):
    """Append rows to a CSV file, writing the header when necessary."""
    if not rows:
        return

    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    frame = pd.DataFrame(rows)
    write_header = not filepath.exists() or filepath.stat().st_size == 0

    frame.to_csv(
        filepath,
        mode="a",
        header=write_header,
        index=False,
    )


def make_summary(results):
    """Summarise replicate-level performance by procedure and setting."""
    results = results.copy()

    # Fixed-Gamma procedures retain separate groups.
    # True-Gamma and naive procedures are pooled across replicates.
    results["gamma_group"] = results["gamma"].astype("string")
    results.loc[
        results["procedure"] == "exact_G_true_gamma",
        "gamma_group",
    ] = "true_gamma"
    results.loc[
        results["procedure"] == "naive",
        "gamma_group",
    ] = "not_applicable"

    grouping = [
        "scenario",
        "n_cal",
        "procedure",
        "gamma_group",
    ]

    summary = (
        results.groupby(grouping, dropna=False)
        .agg(
            n_replicates=("coverage", "count"),
            mean_coverage=("coverage", "mean"),
            fifth_percentile_coverage=(
                "coverage",
                lambda x: x.quantile(0.05),
            ),
            mean_relative_bound=("relative_mean_bound", "mean"),
            mean_zero_fraction=("zero_fraction", "mean"),
            mean_tau=("tau", "mean"),
            sd_tau=("tau", "std"),
            mean_gamma_true=("gamma_true", "mean"),
            mean_gamma=("gamma", "mean"),
            sd_gamma=("gamma", "std"),
            min_gamma=("gamma", "min"),
            max_gamma=("gamma", "max"),
            mean_oracle_bound=("oracle_mean_bound", "mean"),
        )
        .reset_index()
    )

    return summary


def run_experiment(
    n_reps=N_REPS,
    scenarios=None,
    n_cal_values=None,
    output_dir=OUT,
):
    """Run the requested simulation settings with incremental saving."""

    if scenarios is None:
        scenarios = list(SCENARIOS)

    if n_cal_values is None:
        n_cal_values = list(N_CAL_VALUES)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results_file = output_dir / "replicate_results.csv"
    failures_file = output_dir / "failed_replicates.csv"
    summary_file = output_dir / "summary.csv"

    # Start a fresh output set for each explicitly launched experiment.
    # Existing files are not overwritten automatically.
    if results_file.exists() or failures_file.exists():
        raise FileExistsError(
            f"Output files already exist in {output_dir}. "
            "Choose a new output directory or archive the previous results."
        )

    scenario_items = list(SCENARIOS.items())

    for scenario in scenarios:
        if scenario not in SCENARIOS:
            raise ValueError(f"Unknown scenario: {scenario}")

    for n_cal in n_cal_values:
        if n_cal not in N_CAL_VALUES:
            raise ValueError(f"Unsupported calibration size: {n_cal}")

    total_settings = len(scenarios) * len(n_cal_values) * n_reps
    completed = 0
    successful = 0
    failed = 0

    print(f"Starting simulation: {total_settings} replicate settings")
    print(f"Scenarios: {scenarios}")
    print(f"Calibration sizes: {n_cal_values}")
    print(f"Replicates per setting: {n_reps}")
    print(f"Output directory: {output_dir}", flush=True)

    for scenario in scenarios:
        scenario_index = [name for name, _ in scenario_items].index(scenario)
        theta = SCENARIOS[scenario]

        for ncal_index, n_cal in enumerate(N_CAL_VALUES):
            if n_cal not in n_cal_values:
                continue

            for replicate in range(1, n_reps + 1):

                seed = (
                    BASE_SEED
                    + scenario_index * 10_000_000
                    + ncal_index * 1_000_000
                    + replicate
                )

                try:
                    rows = run_one_replicate(
                        scenario=scenario,
                        theta=theta,
                        n_cal=n_cal,
                        replicate=replicate,
                        seed=seed,
                    )

                    append_rows(rows, results_file)
                    successful += 1

                except Exception as exc:
                    failure = {
                        "scenario": scenario,
                        "theta": float(theta),
                        "n_cal": int(n_cal),
                        "replicate": int(replicate),
                        "seed": int(seed),
                        "error_type": type(exc).__name__,
                        "error_message": str(exc),
                    }

                    append_rows([failure], failures_file)
                    failed += 1

                    print(
                        f"FAILED: {scenario}, n_cal={n_cal}, "
                        f"replicate={replicate}: {type(exc).__name__}: {exc}",
                        flush=True,
                    )

                completed += 1

                if completed % 1 == 0:
                    print(
                        f"Progress: {completed}/{total_settings}; "
                        f"successful={successful}; failed={failed}",
                        flush=True,
                    )

    if results_file.exists():
        results = pd.read_csv(results_file)

        if not results.empty:
            summary = make_summary(results)
            summary.to_csv(summary_file, index=False)

            print("\nSimulation summary saved:", summary_file)
            print(summary.to_string(index=False))

    print("\nSimulation finished.")
    print(f"Successful replicates: {successful}")
    print(f"Failed replicates: {failed}")
    print(f"Procedure-level results: {results_file}")
    print(f"Failure log: {failures_file}")


# ------------------------------------------------------------
# Command-line interface
# ------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run sensitivity-robust conformal survival simulations."
    )

    parser.add_argument(
        "--reps",
        type=int,
        default=N_REPS,
        help="Number of replicates per scenario and calibration size.",
    )

    parser.add_argument(
        "--scenarios",
        nargs="+",
        choices=list(SCENARIOS),
        default=list(SCENARIOS),
    )

    parser.add_argument(
        "--n-cal-values",
        nargs="+",
        type=int,
        choices=N_CAL_VALUES,
        default=N_CAL_VALUES,
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(OUT),
    )

    args = parser.parse_args()

    if args.reps < 1:
        parser.error("--reps must be at least 1.")

    run_experiment(
        n_reps=args.reps,
        scenarios=args.scenarios,
        n_cal_values=args.n_cal_values,
        output_dir=args.output_dir,
    )

