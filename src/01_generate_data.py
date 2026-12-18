import numpy as np
import pandas as pd
from pathlib import Path

# Sample sizes
N_TRAIN = 2000
N_TEST = 2000
N_CAL_VALUES = [500, 2000]

# Dependence scenarios
SCENARIOS = {
    "independent": 0.0,
    "moderate": np.log(3.0),
    "strong": np.log(10.0)
}

BASE_SEED = 20261203
OUT = Path("results/pilot_dgm")
OUT.mkdir(parents=True, exist_ok=True)


def generate_data(n, theta, rng):

    # Five observed baseline covariates
    X = rng.uniform(0, 1, size=(n, 5))
    X1, X2, X3, X4, X5 = X.T

    eta = X1 - X2 + 0.5 * X3

    # Latent binary variable
    U = rng.binomial(1, 0.5, size=n)

    # Event time
    epsilon = rng.normal(0, 1, size=n)
    T = np.exp(1.5 + eta - 2.0 * U + 0.4 * epsilon)

    # Censoring time: inverse cumulative-hazard transform
    E = rng.exponential(scale=1.0, size=n)
    multiplier = np.exp(0.3 * eta + theta * (U - 0.5))
    C = 6.0 * (E / multiplier) ** (1.0 / 0.7)

    # Observed survival data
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
        "U_fraction": data.U.mean()
    }


def main():

    summaries = []

    for scenario, theta in SCENARIOS.items():

        for n_cal in N_CAL_VALUES:

            seed = (
                BASE_SEED
                + 100000 * list(SCENARIOS).index(scenario)
                + n_cal
            )

            rng = np.random.default_rng(seed)

            train = generate_data(N_TRAIN, theta, rng)
            cal = generate_data(n_cal, theta, rng)
            test = generate_data(N_TEST, theta, rng)

            folder = OUT / scenario / f"ncal_{n_cal}"
            folder.mkdir(parents=True, exist_ok=True)

            train.to_csv(folder / "train.csv", index=False)
            cal.to_csv(folder / "calibration.csv", index=False)
            test.to_csv(folder / "test.csv", index=False)

            summaries.append(summarize(train, scenario, "train"))
            summaries.append(summarize(cal, scenario, "calibration"))
            summaries.append(summarize(test, scenario, "test"))

            print(f"Generated {scenario}: n_cal={n_cal}")

    result = pd.DataFrame(summaries)
    result.to_csv(OUT / "pilot_summary.csv", index=False)

    print("\nPILOT DGM SUMMARY")
    print(result.round(4).to_string(index=False))
    print(f"\nSaved to: {OUT.resolve()}")


if __name__ == "__main__":
    main()
