import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path("src").resolve()))

from importlib.util import spec_from_file_location, module_from_spec

spec = spec_from_file_location(
    "reference_module",
    "src/02_true_censoring_reference.py"
)
reference = module_from_spec(spec)
spec.loader.exec_module(reference)

INPUT = Path("results/horizon_selection/horizon_selection_summary.csv")
OUT = Path("results/true_reference")
OUT.mkdir(parents=True, exist_ok=True)

THETA = {
    "independent": 0.0,
    "moderate": np.log(3.0),
    "strong": np.log(10.0)
}

N_X = 2001
N_TIME = 2400


def make_eta_grid():
    eta_grid = np.linspace(-1.0, 1.5, N_X)
    X = np.zeros((N_X, 5))

    for j, value in enumerate(eta_grid):
        if value < 0:
            X[j, 1] = -value
        elif value <= 1:
            X[j, 0] = value
        else:
            X[j, 0] = 1.0
            X[j, 2] = 2.0 * (value - 1.0)

    X[:, 3:] = 0.5
    return X


def main():
    horizons = pd.read_csv(INPUT)
    X = make_eta_grid()

    results = []

    for _, row in horizons.iterrows():
        scenario = row["scenario"]
        tau = float(row["tau"])
        theta = THETA[scenario]

        result = reference.calculate_reference(
            X=X,
            theta=theta,
            tau=tau,
            n_time=N_TIME
        )

        results.append({
            "scenario": scenario,
            "n_cal": int(row["n_cal"]),
            "tau": tau,
            "gamma1_grid": result["gamma1"],
            "gamma3_grid": result["gamma3"],
            "gamma_true_grid": result["gamma_true_grid"],
            "eta_at_gamma1": result["eta_at_gamma1"],
            "time_at_gamma1": result["time_at_gamma1"],
            "eta_at_gamma3": result["eta_at_gamma3"],
            "min_G0_tau": result["min_G0_tau"]
        })

        print(
            f"{scenario:12s} n_cal={int(row['n_cal']):4d} "
            f"tau={tau:.5f} "
            f"Gamma1={result['gamma1']:.5f} "
            f"Gamma3={result['gamma3']:.5f} "
            f"Gamma={result['gamma_true_grid']:.5f}"
        )

    output = pd.DataFrame(results)
    output.to_csv(OUT / "pilot_true_gamma.csv", index=False)

    print("\nPILOT TRUE-GAMMA SUMMARY")
    print(output.round(5).to_string(index=False))
    print(f"\nSaved to: {(OUT / 'pilot_true_gamma.csv').resolve()}")


if __name__ == "__main__":
    main()
