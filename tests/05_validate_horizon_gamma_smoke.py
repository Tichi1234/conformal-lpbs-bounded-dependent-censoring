import csv
import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
N_REPS = 1
N_TRAIN = 2000
N_CAL_VALUES = [500]

SCENARIOS = {
    "independent": 0.0,
    # "moderate": np.log(3.0),
    # "strong": np.log(10.0),
}

BASE_SEED = 20261203

N_X = 501
N_TIME = 800

OUT_DIR = Path("results/validation_horizon_gamma_smoke")
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_FILE = OUT_DIR / "replicate_results.csv"


# ------------------------------------------------------------
# Import existing validated scripts without modifying them
# ------------------------------------------------------------
def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dgm = load_module("data_generator", "src/01_generate_data.py")
aft = load_module("aft_functions", "src/03_fit_aft_select_tau.py")
reference = load_module(
    "reference_functions", "src/02_true_censoring_reference.py"
)


# ------------------------------------------------------------
# Construct valid covariate profiles spanning eta in [-1, 1.5]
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
    return X


X_REFERENCE = make_reference_profiles(N_X)


# ------------------------------------------------------------
# Output initialization
# ------------------------------------------------------------
FIELDS = [
    "scenario",
    "theta",
    "n_cal",
    "replicate",
    "seed",
    "tau",
    "eligible_fraction",
    "event_sigma",
    "censor_sigma",
    "event_converged",
    "censor_converged",
    "event_gradient_norm",
    "censor_gradient_norm",
    "event_nll",
    "censor_nll",
    "gamma1",
    "gamma3",
    "gamma_common",
    "eta_at_gamma1",
    "time_at_gamma1",
    "eta_at_gamma3",
    "min_G0_tau",
    "min_pi_tau",
    "status",
    "error",
]


# Start a fresh output file for this run.
with OUT_FILE.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=FIELDS)
    writer.writeheader()


# ------------------------------------------------------------
# Main validation
# ------------------------------------------------------------
start_all = time.perf_counter()
completed = 0
failed = 0
total = len(SCENARIOS) * len(N_CAL_VALUES) * N_REPS

for scenario_index, (scenario, theta) in enumerate(SCENARIOS.items()):

    for ncal_index, n_cal in enumerate(N_CAL_VALUES):

        print(
            f"\nStarting {scenario}, n_cal={n_cal}: "
            f"{N_REPS} replicates",
            flush=True,
        )

        for rep in range(1, N_REPS + 1):

            # Independent, reproducible seed for each setting/replicate.
            seed = (
                BASE_SEED
                + scenario_index * 10_000_000
                + ncal_index * 1_000_000
                + rep
            )

            row = {
                "scenario": scenario,
                "theta": theta,
                "n_cal": n_cal,
                "replicate": rep,
                "seed": seed,
                "status": "failed",
                "error": "",
            }

            try:
                rng = np.random.default_rng(seed)

                train = dgm.generate_data(
                    N_TRAIN, theta, rng
                )

                # Event-time AFT model.
                event_fit = aft.fit_lognormal_aft(
                    train, train["Delta"].to_numpy()
                )

                # Censoring-time AFT model.
                censor_fit = aft.fit_lognormal_aft(
                    train, 1 - train["Delta"].to_numpy()
                )

                # Select the horizon using the existing rule.
                tau, diagnostic = aft.select_horizon(
                    train, censor_fit
                )

                eligible_fraction = float(
                    diagnostic.loc[
                        diagnostic["tau_candidate"] == tau,
                        "eligible_fraction",
                    ].iloc[0]
                )

                # Calculate the sensitivity parameters.
                result = reference.calculate_reference(
                    X_REFERENCE,
                    theta,
                    tau,
                    N_TIME,
                )

                row.update({
                    "tau": tau,
                    "eligible_fraction": eligible_fraction,
                    "event_sigma": event_fit["sigma"],
                    "censor_sigma": censor_fit["sigma"],
                    "event_converged": event_fit["converged"],
                    "censor_converged": censor_fit["converged"],
                    "event_gradient_norm": event_fit["gradient_norm"],
                    "censor_gradient_norm": censor_fit["gradient_norm"],
                    "event_nll": event_fit["negative_log_likelihood"],
                    "censor_nll": censor_fit["negative_log_likelihood"],
                    "gamma1": result["gamma1"],
                    "gamma3": result["gamma3"],
                    "gamma_common": result["gamma_true_grid"],
                    "eta_at_gamma1": result["eta_at_gamma1"],
                    "time_at_gamma1": result["time_at_gamma1"],
                    "eta_at_gamma3": result["eta_at_gamma3"],
                    "min_G0_tau": result["min_G0_tau"],
                    "min_pi_tau": result["min_pi_tau"],
                    "status": "success",
                })

                completed += 1

            except Exception as exc:
                row["error"] = repr(exc)
                failed += 1

            # Write each replicate immediately to protect completed work.
            with OUT_FILE.open("a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDS)
                writer.writerow(row)

            if rep % 10 == 0 or rep == N_REPS:
                elapsed = time.perf_counter() - start_all
                print(
                    f"{scenario}, n_cal={n_cal}, "
                    f"replicate={rep}/{N_REPS}; "
                    f"completed={completed}, failed={failed}, "
                    f"elapsed={elapsed / 60:.1f} min",
                    flush=True,
                )


# ------------------------------------------------------------
# Final summary
# ------------------------------------------------------------
data = pd.read_csv(OUT_FILE)
successful = data[data["status"] == "success"].copy()

if not successful.empty:
    summary = (
        successful.groupby(["scenario", "n_cal"])
        .agg(
            successful_reps=("replicate", "count"),
            mean_tau=("tau", "mean"),
            sd_tau=("tau", "std"),
            min_tau=("tau", "min"),
            max_tau=("tau", "max"),
            mean_gamma1=("gamma1", "mean"),
            sd_gamma1=("gamma1", "std"),
            min_gamma1=("gamma1", "min"),
            max_gamma1=("gamma1", "max"),
            mean_gamma3=("gamma3", "mean"),
            sd_gamma3=("gamma3", "std"),
            mean_gamma=("gamma_common", "mean"),
            min_gamma=("gamma_common", "min"),
            max_gamma=("gamma_common", "max"),
            event_convergence_rate=("event_converged", "mean"),
            censor_convergence_rate=("censor_converged", "mean"),
        )
        .reset_index()
    )

    summary_file = OUT_DIR / "summary.csv"
    summary.to_csv(summary_file, index=False)
    print("\nValidation summary:")
    print(summary.to_string(index=False))
    print(f"\nSummary saved to: {summary_file}")

print(f"\nReplicate results saved to: {OUT_FILE}")
print(f"Successful: {completed}; failed: {failed}")
print(
    f"Total elapsed time: "
    f"{(time.perf_counter() - start_all) / 60:.2f} minutes"
)
