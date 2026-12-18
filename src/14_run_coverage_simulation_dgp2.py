#!/usr/bin/env python3
"""DGP2 coverage simulation; preserves all DGP1 scripts and results."""

from pathlib import Path
import runpy
import math
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

N_REPS = 500
N_TRAIN = 2000
N_TEST = 2000
N_CAL_VALUES = [500, 2000]

SCENARIOS = {
    "independent": 0.0,
    "moderate": 1.5,
    "strong": 1.6,
}

BASE_SEED = 20261206
ALPHA = 0.10
GAMMA_GRID = [1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0]

N_X_REF = 501
N_TIME_REF = 3200
OUT = Path("results/dgp2_coverage_simulation")

# Horizons from the completed DGP2 pilot fits.
TAU = {
    ("independent", 500): 4.567964623,
    ("independent", 2000): 4.642755634,
    ("moderate", 500): 7.702762155,
    ("moderate", 2000): 7.745831966,
    ("strong", 500): 7.421841531,
    ("strong", 2000): 8.413598039,
}

# Corrected sensitivity values established previously.
# Independent censoring has Gamma exactly equal to one.
GAMMA_TRUE = {
    ("independent", 500): 1.0,
    ("independent", 2000): 1.0,
    ("moderate", 500): 8.529063,
    ("moderate", 2000): 8.527746,
    ("strong", 500): 13.182831,
    ("strong", 2000): 13.183220,
}

ELIGIBLE_FRACTION = {
    ("independent", 500): 0.9245,
    ("independent", 2000): 0.9310,
    ("moderate", 500): 0.9110,
    ("moderate", 2000): 0.9040,
    ("strong", 500): 0.9000,
    ("strong", 2000): 0.9115,
}


def load_components():
    gen = runpy.run_path("src/11b_generate_dgp2_calibrated.py")
    aft = runpy.run_path("src/13_fit_weibull_aft_select_tau_dgp2.py")
    ref = runpy.run_path("src/12_true_censoring_reference_dgp2.py")
    pred = runpy.run_path("src/06_prediction_procedures.py")
    return gen, aft, ref, pred


def design_matrix(data):
    x = data[[f"X{i}" for i in range(1, 6)]].to_numpy(dtype=float)
    return np.column_stack([np.ones(len(data)), x])


def make_reference_profiles():
    eta_grid = np.linspace(-1.0, 1.5, N_X_REF)
    x = np.zeros((N_X_REF, 5), dtype=float)

    for j, eta in enumerate(eta_grid):
        if eta < 0.0:
            x[j, 1] = -eta
        elif eta <= 1.0:
            x[j, 0] = eta
        else:
            x[j, 0] = 1.0
            x[j, 2] = 2.0 * (eta - 1.0)

    x[:, 3:] = 0.5
    return eta_grid, x


def make_reference_surface(theta, tau, calculate_reference):
    eta_grid, x_ref = make_reference_profiles()

    # Construct the reference probability surface once per setting.
    result = calculate_reference(
        X=x_ref,
        theta=theta,
        tau=float(tau),
        n_time=N_TIME_REF,
    )

    return RegularGridInterpolator(
        (eta_grid, result["time"]),
        result["G0"],
        bounds_error=False,
        fill_value=None,
    )


def evaluate_surface(interpolator, eta, time):
    eta = np.asarray(eta, dtype=float)
    time = np.asarray(time, dtype=float)

    if time.ndim == 0:
        time = np.full(eta.shape, float(time))

    return interpolator(np.column_stack([eta, time]))


def oracle_q10_mixture(eta):
    """True conditional 10th percentile, marginalising over latent U."""
    eta = np.asarray(eta, dtype=float)

    scale0 = np.exp(1.5 + eta)
    scale1 = np.exp(-0.5 + eta)

    lo = np.zeros_like(eta)
    hi = 3.0 * scale0

    for _ in range(80):
        mid = 0.5 * (lo + hi)

        survival = (
            0.5 * np.exp(-((mid / scale0) ** 1.5))
            + 0.5 * np.exp(-((mid / scale1) ** 1.5))
        )

        above_q10 = survival > 0.90
        lo = np.where(above_q10, mid, lo)
        hi = np.where(above_q10, hi, mid)

    return 0.5 * (lo + hi)


def conformal_quantile(scores, alpha):
    scores = np.asarray(scores, dtype=float)
    scores = scores[np.isfinite(scores)]

    if scores.size == 0:
        raise ValueError("No finite calibration scores available.")

    k = int(math.ceil((scores.size + 1) * (1.0 - alpha)))
    return np.sort(scores)[min(max(k - 1, 0), scores.size - 1)]


def metric_row(metadata, procedure, gamma, bound, test_time, oracle,
               n_calibration, n_clipped=0, clip_threshold=np.nan):
    bound = np.asarray(bound, dtype=float)
    oracle_mean = float(np.mean(oracle))
    mean_bound = float(np.mean(bound))

    return {
        **metadata,
        "procedure": procedure,
        "gamma": float(gamma),
        "coverage": float(np.mean(test_time >= bound)),
        "mean_bound": mean_bound,
        "oracle_mean_bound": oracle_mean,
        "relative_mean_bound": (
            mean_bound / oracle_mean if oracle_mean > 0 else np.nan
        ),
        "zero_fraction": float(np.mean(bound <= 0.0)),
        "n_calibration": int(n_calibration),
        "n_clipped": int(n_clipped),
        "clip_threshold": (
            float(clip_threshold) if np.isfinite(clip_threshold) else np.nan
        ),
        "status": "ok",
    }


def run_one_replicate(
    scenario, theta, n_cal, replicate, seed,
    components, reference_interpolator
):
    gen, aft, _ref, pred = components
    rng = np.random.default_rng(seed)

    # Fresh independent training, calibration, and test samples.
    train = gen["generate_data"](N_TRAIN, theta, rng)
    cal = gen["generate_data"](n_cal, theta, rng)
    test = gen["generate_data"](N_TEST, theta, rng)

    event_fit = aft["fit_weibull_aft"](
        train, train["Delta"].to_numpy()
    )
    censor_fit = aft["fit_lognormal_aft"](
        train, 1 - train["Delta"].to_numpy()
    )

    key = (scenario, n_cal)
    tau = TAU[key]
    gamma_true = GAMMA_TRUE[key]

    x_cal = design_matrix(cal)
    x_test = design_matrix(test)

    m_cal = (
        np.exp(x_cal @ event_fit["beta"])
        * (-np.log(0.90)) ** (1.0 / event_fit["shape"])
    )
    m_test = (
        np.exp(x_test @ event_fit["beta"])
        * (-np.log(0.90)) ** (1.0 / event_fit["shape"])
    )

    y_cal = cal["Y"].to_numpy(dtype=float)
    delta_cal = cal["Delta"].to_numpy(dtype=int)

    t_bar = np.minimum(y_cal, tau)
    bar_delta = (delta_cal == 1) | (y_cal >= tau)

    scores = (m_cal - t_bar)[bar_delta]
    if scores.size == 0:
        raise ValueError("No usable truncated calibration observations.")

    eta_cal = cal["eta"].to_numpy(dtype=float)[bar_delta]
    eta_test = test["eta"].to_numpy(dtype=float)

    g0_cal = evaluate_surface(
        reference_interpolator, eta_cal, t_bar[bar_delta]
    )
    g0_test = evaluate_surface(
        reference_interpolator, eta_test, tau
    )

    ghat_cal_all = aft["predict_lognormal_survival"](
        censor_fit, x_cal, t_bar
    )
    ghat_test = aft["predict_lognormal_survival"](
        censor_fit, x_test, tau
    )
    ghat_cal = ghat_cal_all[bar_delta]

    # Numerical protection for probability calculations.
    eps = 1e-10
    ghat_cal = np.clip(ghat_cal, eps, 1.0 - eps)
    ghat_test = np.clip(ghat_test, eps, 1.0 - eps)
    g0_cal = np.clip(g0_cal, eps, 1.0 - eps)
    g0_test = np.clip(g0_test, eps, 1.0 - eps)

    test_time = test["T"].to_numpy(dtype=float)

    # Oracle benchmark integrates over the unobserved binary U.
    oracle = np.minimum(oracle_q10_mixture(eta_test), tau)

    metadata = {
        "scenario": scenario,
        "theta": float(theta),
        "n_cal": int(n_cal),
        "replicate": int(replicate),
        "seed": int(seed),
        "tau": float(tau),
        "gamma_true": float(gamma_true),
        "eligible_fraction": float(ELIGIBLE_FRACTION[key]),
        "event_converged": bool(event_fit["converged"]),
        "censor_converged": bool(censor_fit["converged"]),
        "event_gradient_norm": float(event_fit["gradient_norm"]),
        "censor_gradient_norm": float(censor_fit["gradient_norm"]),
    }

    rows = []

    # Naive split-conformal benchmark.
    naive_q = conformal_quantile(m_cal - y_cal, ALPHA)
    rows.append(metric_row(
        metadata, "naive", np.nan, m_test - naive_q,
        test_time, oracle, len(y_cal)
    ))

    # Estimated and exact censoring references over the fixed Gamma grid.
    for gamma in GAMMA_GRID:
        ans = pred["algorithm1_lower_bounds"](
            scores, ghat_cal, ghat_test, m_test, tau, gamma,
            alpha=ALPHA, clip_calibration=False,
        )
        rows.append(metric_row(
            metadata, "estimated_G", gamma, ans["lower_bound"],
            test_time, oracle, ans["n_calibration"],
            ans["n_clipped"], ans["clip_threshold"],
        ))

        ans = pred["algorithm1_lower_bounds"](
            scores, g0_cal, g0_test, m_test, tau, gamma,
            alpha=ALPHA, clip_calibration=False,
        )
        rows.append(metric_row(
            metadata, "exact_G", gamma, ans["lower_bound"],
            test_time, oracle, ans["n_calibration"],
            ans["n_clipped"], ans["clip_threshold"],
        ))

    # Exact reference at the corrected sensitivity parameter.
    ans = pred["algorithm1_lower_bounds"](
        scores, g0_cal, g0_test, m_test, tau, gamma_true,
        alpha=ALPHA, clip_calibration=False,
    )
    rows.append(metric_row(
        metadata, "exact_G_true_gamma", gamma_true,
        ans["lower_bound"], test_time, oracle,
        ans["n_calibration"], ans["n_clipped"], ans["clip_threshold"],
    ))

    # Clipped-weight diagnostic; this is not assumed to retain the
    # original finite-sample guarantee.
    ans = pred["algorithm1_lower_bounds"](
        scores, ghat_cal, ghat_test, m_test, tau, 1.0,
        alpha=ALPHA, clip_calibration=True,
    )
    rows.append(metric_row(
        metadata, "estimated_G_clipped", 1.0,
        ans["lower_bound"], test_time, oracle,
        ans["n_calibration"], ans["n_clipped"], ans["clip_threshold"],
    ))

    if len(rows) != 21:
        raise RuntimeError(f"Expected 21 rows; obtained {len(rows)}.")

    return rows


def append_rows(rows, path):
    pd.DataFrame(rows).to_csv(
        path, mode="a", header=not path.exists(), index=False
    )


def make_summary(results):
    grouping = ["scenario", "n_cal", "procedure", "gamma"]

    summary = results.groupby(grouping, dropna=False).agg(
        n_replicates=("coverage", "size"),
        mean_coverage=("coverage", "mean"),
        sd_coverage=("coverage", "std"),
        q05_coverage=("coverage", lambda x: x.quantile(0.05)),
        mean_bound=("mean_bound", "mean"),
        mean_oracle_bound=("oracle_mean_bound", "mean"),
        mean_relative_bound=("relative_mean_bound", "mean"),
        mean_zero_fraction=("zero_fraction", "mean"),
        mean_tau=("tau", "mean"),
        mean_gamma_true=("gamma_true", "mean"),
    ).reset_index()

    summary["se_coverage"] = (
        summary["sd_coverage"] / np.sqrt(summary["n_replicates"])
    )
    return summary


def run_experiment(
    n_reps=N_REPS, scenarios=None,
    n_cal_values=None, output_dir=OUT
):
    if scenarios is None:
        scenarios = list(SCENARIOS)
    if n_cal_values is None:
        n_cal_values = list(N_CAL_VALUES)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results_file = output_dir / "replicate_results.csv"
    failures_file = output_dir / "failed_replicates.csv"
    summary_file = output_dir / "summary.csv"

    if results_file.exists() or failures_file.exists():
        raise FileExistsError(
            f"Output files already exist in {output_dir}. "
            "Choose a new output directory."
        )

    for scenario in scenarios:
        if scenario not in SCENARIOS:
            raise ValueError(f"Unknown scenario: {scenario}")

    for n_cal in n_cal_values:
        if n_cal not in N_CAL_VALUES:
            raise ValueError(f"Unsupported calibration size: {n_cal}")

    components = load_components()
    calculate_reference = components[2]["calculate_reference"]

    # Construct each reference surface once, not once per replicate.
    reference_cache = {}
    for scenario in scenarios:
        for n_cal in n_cal_values:
            key = (scenario, n_cal)
            reference_cache[key] = make_reference_surface(
                SCENARIOS[scenario],
                TAU[key],
                calculate_reference,
            )

    total = len(scenarios) * len(n_cal_values) * n_reps
    completed = successful = failed = 0

    print(f"Starting DGP2 simulation: {total} replicate settings")
    print(f"Scenarios: {scenarios}")
    print(f"Calibration sizes: {n_cal_values}")
    print(f"Replicates per setting: {n_reps}")
    print(f"Output directory: {output_dir}", flush=True)

    scenario_order = list(SCENARIOS)

    for scenario in scenarios:
        scenario_index = scenario_order.index(scenario)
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
                        scenario, theta, n_cal, replicate, seed,
                        components, reference_cache[(scenario, n_cal)]
                    )
                    append_rows(rows, results_file)
                    successful += 1

                except Exception as exc:
                    append_rows([{
                        "scenario": scenario,
                        "theta": float(theta),
                        "n_cal": int(n_cal),
                        "replicate": int(replicate),
                        "seed": int(seed),
                        "error_type": type(exc).__name__,
                        "error_message": str(exc),
                    }], failures_file)

                    failed += 1
                    print(
                        f"FAILED: {scenario}, n_cal={n_cal}, "
                        f"replicate={replicate}: {type(exc).__name__}: {exc}",
                        flush=True,
                    )

                completed += 1
                print(
                    f"Progress: {completed}/{total}; "
                    f"successful={successful}; failed={failed}",
                    flush=True,
                )

    if results_file.exists():
        results = pd.read_csv(results_file)
        if not results.empty:
            summary = make_summary(results)
            summary.to_csv(summary_file, index=False)
            print("\nSummary saved:", summary_file)
            print(summary.to_string(index=False))

    print("\nSimulation finished.")
    print(f"Successful replicates: {successful}")
    print(f"Failed replicates: {failed}")
    print("Procedure-level results:", results_file)
    print("Failure log:", failures_file)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run DGP2 sensitivity-robust conformal survival simulations."
    )
    parser.add_argument("--reps", type=int, default=N_REPS)
    parser.add_argument(
        "--scenarios", nargs="+",
        choices=list(SCENARIOS), default=list(SCENARIOS)
    )
    parser.add_argument(
        "--n-cal-values", nargs="+",
        type=int, choices=N_CAL_VALUES, default=N_CAL_VALUES
    )
    parser.add_argument("--output-dir", type=str, default=str(OUT))

    args = parser.parse_args()

    if args.reps < 1:
        parser.error("--reps must be at least 1")

    run_experiment(
        args.reps, args.scenarios,
        args.n_cal_values, args.output_dir
    )
