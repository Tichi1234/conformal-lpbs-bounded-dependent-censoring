import numpy as np
import pandas as pd
from pathlib import Path

N_TRAIN = 2000
N_TEST = 2000
N_CAL_VALUES = [500, 2000]

SCENARIOS = {
    "independent": 0.0,
    "moderate": np.log(3.0),
    "strong": np.log(10.0),
}

BASE_SEED = 20261205
EVENT_SHAPE = 1.5
CENSOR_LOG_SD = 0.6

OUT = Path("results/dgp2_pilot")
OUT.mkdir(parents=True, exist_ok=True)


def generate_data(n, theta, rng):
    X = rng.uniform(0, 1, size=(n, 5))
    X1, X2, X3, X4, X5 = X.T

    eta = X1 - X2 + 0.5 * X3
    U = rng.binomial(1, 0.5, size=n)

    # Weibull accelerated failure-time event model.
    E_T = rng.exponential(scale=1.0, size=n)
    event_scale = np.exp(1.5 + eta - 2.0 * U)
    T = event_scale * E_T ** (1.0 / EVENT_SHAPE)

    # Lognormal censoring model.
    Z_C = rng.normal(0, 1, size=n)
    log_C = (
        np.log(6.0)
        - 0.3 * eta
        - theta * (U - 0.5)
        + CENSOR_LOG_SD * Z_C
    )
    C = np.exp(log_C)

    Y = np.minimum(T, C)
    Delta = (T <= C).astype(int)

    return pd.DataFrame({
        "X1": X1, "X2": X2, "X3": X3,
        "X4": X4, "X5": X5,
        "eta": eta, "U": U,
        "T": T, "C": C,
        "Y": Y, "Delta": Delta
    })


def summarize(data, scenario, dataset):
    return {
        "scenario": scenario,
        "dataset": dataset,
        "n": len(data),
        "events": int(data.Delta.sum()),
        "event_fraction": data.Delta.mean(),
        "censored": int((1 - data.Delta).sum()),
        "censoring_fraction": (1 - data.Delta).mean(),
        "median_T": data["T"].median(),
        "median_C": data.C.median(),
        "median_Y": data.Y.median(),
        "U_fraction": data.U.mean(),
    }


def main():
    summaries = []

    for scenario_index, (scenario, theta) in enumerate(SCENARIOS.items()):
        for n_cal in N_CAL_VALUES:
            seed = BASE_SEED + scenario_index * 100000 + n_cal
            rng = np.random.default_rng(seed)

            train = generate_data(N_TRAIN, theta, rng)
            cal = generate_data(n_cal, theta, rng)
            test = generate_data(N_TEST, theta, rng)

            folder = OUT / scenario / f"ncal_{n_cal}"
            folder.mkdir(parents=True, exist_ok=True)

            train.to_csv(folder / "train.csv", index=False)
            cal.to_csv(folder / "calibration.csv", index=False)
            test.to_csv(folder / "test.csv", index=False)

            summaries.extend([
                summarize(train, scenario, "train"),
                summarize(cal, scenario, "calibration"),
                summarize(test, scenario, "test"),
            ])

            print(f"Generated {scenario}: n_cal={n_cal}")

    result = pd.DataFrame(summaries)
    result.to_csv(OUT / "pilot_summary.csv", index=False)

    print("\nDGP 2 PILOT SUMMARY")
    print(result.round(4).to_string(index=False))
    print(f"\nSaved to: {OUT.resolve()}")


if __name__ == "__main__":
    main()
