import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr


# DGM parameters
SIGMA_T = 0.4
C_SCALE = 6.0
C_SHAPE = 0.7
U_VALUES = np.array([0.0, 1.0])
U_PROBS = np.array([0.5, 0.5])

BASE = Path("results/pilot_dgm")
OUT = Path("results/true_reference")
OUT.mkdir(parents=True, exist_ok=True)


def event_components(t, eta):
    """
    Return S_T(t | x,u) and f_T(t | x,u).

    Shapes:
        t:   (m,)
        eta: (n,)
        outputs: (n,m,2)
    """
    mu = (
        1.5
        + eta[:, None, None]
        - 2.0 * U_VALUES[None, None, :]
    )

    z = (
        np.log(t)[None, :, None] - mu
    ) / SIGMA_T

    survival = ndtr(-z)
    density = (
        np.exp(-0.5 * z**2)
        / (t[None, :, None] * SIGMA_T * np.sqrt(2.0 * np.pi))
    )

    return survival, density


def censor_components(t, eta, theta):
    """
    Return G_C(t | x,u) and lambda_C(t | x,u).
    """
    multiplier = np.exp(
        0.3 * eta[:, None, None]
        + theta * (U_VALUES[None, None, :] - 0.5)
    )

    cumulative_hazard = (
        (t[None, :, None] / C_SCALE) ** C_SHAPE
        * multiplier
    )

    survival = np.exp(-cumulative_hazard)

    hazard = (
        C_SHAPE
        * (t[None, :, None] / C_SCALE) ** C_SHAPE
        / t[None, :, None]
        * multiplier
    )

    return survival, hazard


def logit(p):
    eps = 1e-12
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p) - np.log1p(-p)


def calculate_reference(X, theta, tau, n_time):
    """
    Calculate:
      G0*(t|x): cause-specific censoring reference
      pi(t,x):  observation probability for t < tau
      pi_tau:   observation probability at the truncation horizon

    The cause-specific cumulative hazard is integrated using
    midpoint quadrature.
    """
    eta = X[:, 0] - X[:, 1] + 0.5 * X[:, 2]
    n = len(X)

    # Time nodes and interval midpoints.
    dt = tau / n_time
    time = np.linspace(0.0, tau, n_time + 1)
    midpoint = (time[:-1] + time[1:]) / 2.0

    # Cause-specific censoring hazard at interval midpoints.
    S_mid, _ = event_components(midpoint, eta)
    G_mid, lambda_mid = censor_components(midpoint, eta, theta)

    risk_weights = (
        S_mid * G_mid * U_PROBS[None, None, :]
    )

    numerator = np.sum(risk_weights * lambda_mid, axis=2)
    denominator = np.sum(risk_weights, axis=2)

    lambda_cs_mid = numerator / denominator

    cumulative_hazard = np.zeros((n, n_time + 1))
    cumulative_hazard[:, 1:] = np.cumsum(
        lambda_cs_mid * dt, axis=1
    )

    G0 = np.exp(-cumulative_hazard)

    # Exact reference under conditional independent censoring.
    if theta == 0.0:
        G0 = np.exp(
            -(time[None, :] / C_SCALE) ** C_SHAPE
            * np.exp(0.3 * eta[:, None])
        )

    # Continuous-time observation probabilities, 0 < t < tau.
    t_cont = time[1:-1]

    S_cont, f_cont = event_components(t_cont, eta)
    G_cont, _ = censor_components(t_cont, eta, theta)

    pi_cont = (
        np.sum(
            f_cont * G_cont * U_PROBS[None, None, :],
            axis=2
        )
        /
        np.sum(
            f_cont * U_PROBS[None, None, :],
            axis=2
        )
    )

    G0_cont = G0[:, 1:-1]

    # Horizon observation probability:
    # P(C >= tau | T >= tau, X=x).
    S_tau, _ = event_components(np.array([tau]), eta)
    G_tau, _ = censor_components(np.array([tau]), eta, theta)

    pi_tau = (
        np.sum(
            S_tau * G_tau * U_PROBS[None, None, :],
            axis=2
        )[:, 0]
        /
        np.sum(
            S_tau * U_PROBS[None, None, :],
            axis=2
        )[:, 0]
    )

    G0_tau = G0[:, -1]

    # Numerical grid approximations to the two sensitivity parameters.
    log_or_cont = logit(pi_cont) - logit(G0_cont)
    idx1 = np.unravel_index(
        np.argmax(np.abs(log_or_cont)), log_or_cont.shape
    )
    gamma1 = np.exp(np.abs(log_or_cont[idx1]))
    eta_at_gamma1 = eta[idx1[0]]
    time_at_gamma1 = t_cont[idx1[1]]
    signed_log_or_gamma1 = log_or_cont[idx1]

    log_or_tau = logit(pi_tau) - logit(G0_tau)
    idx3 = np.argmax(np.abs(log_or_tau))
    gamma3 = np.exp(np.abs(log_or_tau[idx3]))
    eta_at_gamma3 = eta[idx3]
    signed_log_or_gamma3 = log_or_tau[idx3]

    return {
        "time": time,
        "G0": G0,
        "pi_cont": pi_cont,
        "G0_cont": G0_cont,
        "pi_tau": pi_tau,
        "G0_tau": G0_tau,
        "gamma1": gamma1,
        "gamma3": gamma3,
        "gamma_true_grid": max(gamma1, gamma3),
        "eta_at_gamma1": eta_at_gamma1,
        "time_at_gamma1": time_at_gamma1,
        "signed_log_or_gamma1": signed_log_or_gamma1,
        "eta_at_gamma3": eta_at_gamma3,
        "signed_log_or_gamma3": signed_log_or_gamma3,
        "min_G0_tau": np.min(G0_tau),
        "min_pi_tau": np.min(pi_tau),
        "max_pi_tau": np.max(pi_tau),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tau", type=float, required=True,
        help="Provisional truncation horizon"
    )
    parser.add_argument(
        "--n-time", type=int, default=300,
        help="Number of time intervals for numerical integration"
    )
    parser.add_argument(
        "--n-x", type=int, default=1000,
        help="Number of covariate observations used for the diagnostic"
    )
    args = parser.parse_args()

    if args.tau <= 0:
        raise ValueError("tau must be positive")
    if args.n_time < 20:
        raise ValueError("Use at least 20 time intervals")
    if args.n_x < 10:
        raise ValueError("Use at least 10 covariate observations")

    scenarios = {
        "independent": 0.0,
        "moderate": np.log(3.0),
        "strong": np.log(10.0),
    }

    summaries = []

    for scenario, theta in scenarios.items():
        train_file = (
            BASE / scenario / "ncal_2000" / "train.csv"
        )
        data = pd.read_csv(train_file)

        # Deterministic grid over the full feasible support of eta(X).
        # eta = X1 - X2 + 0.5*X3 ranges from -1 to 1.5.
        eta_grid = np.linspace(-1.0, 1.5, args.n_x)
        n_x = len(eta_grid)

        # Construct valid covariate profiles realizing each eta value.
        X = np.zeros((n_x, 5))
        for j, eta_value in enumerate(eta_grid):
            if eta_value < 0.0:
                X[j, 1] = -eta_value
            elif eta_value <= 1.0:
                X[j, 0] = eta_value
            else:
                X[j, 0] = 1.0
                X[j, 2] = 2.0 * (eta_value - 1.0)

        X[:, 3:] = 0.5

        result = calculate_reference(
            X=X,
            theta=theta,
            tau=args.tau,
            n_time=args.n_time
        )

        summaries.append({
            "scenario": scenario,
            "theta": theta,
            "tau": args.tau,
            "n_x": n_x,
            "n_time": args.n_time,
            "gamma1_grid": result["gamma1"],
            "gamma3_grid": result["gamma3"],
            "gamma_true_grid": result["gamma_true_grid"],
            "min_G0_tau": result["min_G0_tau"],
            "min_pi_tau": result["min_pi_tau"],
            "max_pi_tau": result["max_pi_tau"],
        })

        print(f"\n{scenario.upper()}")
        print(f"Gamma 1 (grid):       {result['gamma1']:.6f}")
        print(f"  eta at maximum:     {result['eta_at_gamma1']:.6f}")
        print(f"  time at maximum:    {result['time_at_gamma1']:.6f}")
        print(f"  signed log OR:      {result['signed_log_or_gamma1']:.6f}")
        print(f"Gamma 3 (grid):       {result['gamma3']:.6f}")
        print(f"  eta at maximum:     {result['eta_at_gamma3']:.6f}")
        print(f"  signed log OR:      {result['signed_log_or_gamma3']:.6f}")
        print(f"Common Gamma (grid):  {result['gamma_true_grid']:.6f}")
        print(f"Minimum G0*(tau|X):   {result['min_G0_tau']:.6f}")
        print(f"Range of pi_tau(X):   "
              f"{result['min_pi_tau']:.6f} to "
              f"{result['max_pi_tau']:.6f}")

    summary = pd.DataFrame(summaries)
    output_file = OUT / (
        f"reference_tau_{args.tau:g}_"
        f"ntime_{args.n_time}.csv"
    )
    summary.to_csv(output_file, index=False)

    print("\nSUMMARY")
    print(summary.round(6).to_string(index=False))
    print(f"\nSaved: {output_file.resolve()}")


if __name__ == "__main__":
    main()
