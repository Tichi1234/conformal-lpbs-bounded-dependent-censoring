
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.optimize import minimize
from scipy.special import log_ndtr, ndtri

# ------------------------------------------------------------
# DGP 2: Weibull event-time AFT and lognormal censoring AFT
# ------------------------------------------------------------

BASE = Path("results/dgp2_calibrated")
OUT = Path("results/dgp2_horizon_selection")
OUT.mkdir(parents=True, exist_ok=True)

SCENARIOS = ["independent", "moderate", "strong"]
N_CAL_VALUES = [500, 2000]

QUANTILE_LEVELS = np.arange(0.05, 0.951, 0.01)
X_COLS = ["X1", "X2", "X3", "X4", "X5"]


def design_matrix(data):
    """Intercept plus the five observed baseline covariates."""
    X = data[X_COLS].to_numpy(dtype=float)
    return np.column_stack([np.ones(len(data)), X])


def fit_weibull_aft(data, event_indicator):
    """
    Weibull AFT maximum-likelihood fit under right censoring.

    Parameterisation:
        log(scale_i) = X_i beta
        S(t|X_i) = exp[-(t/scale_i)^shape]

    The Weibull shape is estimated from the training data.
    """
    X = design_matrix(data)
    y = data["Y"].to_numpy(dtype=float)
    event = np.asarray(event_indicator, dtype=int)

    if np.any(y <= 0):
        raise ValueError("Weibull AFT requires positive observed times.")

    log_y = np.log(y)
    p = X.shape[1]

    observed = event == 1
    if observed.sum() <= p:
        raise ValueError("Too few observed events for Weibull AFT initialization.")

    beta_init = np.linalg.lstsq(
        X[observed], log_y[observed], rcond=None
    )[0]

    initial = np.r_[beta_init, np.log(1.5)]

    def objective_and_gradient(parameters):
        beta = parameters[:p]
        log_shape = parameters[p]

        shape = np.exp(log_shape)
        mu = X @ beta

        z = shape * (log_y - mu)
        cumulative_hazard = np.exp(np.clip(z, -700, 700))

        log_likelihood = (
            event * (
                log_shape
                - log_y
                + z
            )
            - cumulative_hazard
        )

        nll = -np.sum(log_likelihood)

        # Derivative of the negative log-likelihood.
        residual = log_y - mu
        score_mu = shape * (
            event - cumulative_hazard
        )

        gradient_beta = X.T @ score_mu

        score_log_shape = (
            event * (1.0 + z)
            - cumulative_hazard * z
        )
        gradient_log_shape = -np.sum(score_log_shape)

        gradient = np.r_[gradient_beta, gradient_log_shape]

        return float(nll), gradient

    result = minimize(
        objective_and_gradient,
        initial,
        method="L-BFGS-B",
        jac=True,
        bounds=[(None, None)] * p + [(-3.0, 3.0)],
        options={
            "maxiter": 5000,
            "ftol": 1e-12,
            "gtol": 1e-7,
            "maxls": 50
        }
    )

    if not np.isfinite(result.fun) or not np.all(
        np.isfinite(result.x)
    ):
        raise RuntimeError(
            f"Weibull AFT optimisation failed: {result.message}"
        )

    beta = result.x[:p]
    shape = float(np.exp(result.x[p]))

    return {
        "beta": beta,
        "shape": shape,
        "converged": bool(result.success),
        "message": str(result.message),
        "gradient_norm": float(np.linalg.norm(result.jac)),
        "negative_log_likelihood": float(result.fun)
    }


def fit_lognormal_aft(data, event_indicator):
    """
    Maximum-likelihood lognormal AFT fit under right censoring.
    Used as the censoring reference working model.
    """
    X = design_matrix(data)
    y = data["Y"].to_numpy(dtype=float)
    event = np.asarray(event_indicator, dtype=int)

    log_y = np.log(y)
    p = X.shape[1]

    observed = event == 1
    if observed.sum() <= p:
        raise ValueError("Too few observed events for AFT initialization.")

    beta_init = np.linalg.lstsq(
        X[observed], log_y[observed], rcond=None
    )[0]

    residuals = log_y[observed] - X[observed] @ beta_init
    sigma_init = max(float(np.std(residuals)), 0.1)
    initial = np.r_[beta_init, np.log(sigma_init)]

    def objective_and_gradient(parameters):
        beta = parameters[:p]
        log_sigma = parameters[p]
        sigma = np.exp(log_sigma)

        mu = X @ beta
        z = (log_y - mu) / sigma

        log_survival = log_ndtr(-z)
        log_density = (
            -log_y
            - log_sigma
            - 0.5 * np.log(2.0 * np.pi)
            - 0.5 * z**2
        )

        log_likelihood = np.where(
            event == 1, log_density, log_survival
        )
        nll = -np.sum(log_likelihood)

        log_phi = (
            -0.5 * z**2 - 0.5 * np.log(2.0 * np.pi)
        )
        inverse_mills = np.exp(
            np.clip(log_phi - log_survival, -700, 700)
        )

        score_mu = np.where(
            event == 1,
            z / sigma,
            inverse_mills / sigma
        )

        score_log_sigma = np.where(
            event == 1,
            -1.0 + z**2,
            inverse_mills * z
        )

        gradient_beta = -(X.T @ score_mu)
        gradient_log_sigma = -np.sum(score_log_sigma)

        gradient = np.r_[gradient_beta, gradient_log_sigma]
        return float(nll), gradient

    result = minimize(
        objective_and_gradient,
        initial,
        method="L-BFGS-B",
        jac=True,
        bounds=[(None, None)] * p + [(-5.0, 3.0)],
        options={
            "maxiter": 5000,
            "ftol": 1e-12,
            "gtol": 1e-7,
            "maxls": 50
        }
    )

    if not np.isfinite(result.fun) or not np.all(
        np.isfinite(result.x)
    ):
        raise RuntimeError(
            f"Lognormal AFT optimisation failed: {result.message}"
        )

    beta = result.x[:p]
    sigma = float(np.exp(result.x[p]))

    return {
        "beta": beta,
        "sigma": sigma,
        "converged": bool(result.success),
        "message": str(result.message),
        "gradient_norm": float(np.linalg.norm(result.jac)),
        "negative_log_likelihood": float(result.fun)
    }


def predict_lognormal_survival(fit, X, time):
    """Estimated conditional censoring survival probability."""
    mu = X @ fit["beta"]
    z = (np.log(time) - mu) / fit["sigma"]
    return np.exp(log_ndtr(-z))


def select_horizon(train, censor_fit):
    """
    Select the largest training-Y quantile-grid value for which
    at least 90% of training subjects have estimated G(t|X) >= 0.5.
    """
    X = design_matrix(train)
    Y = train["Y"].to_numpy(dtype=float)

    quantile_grid = np.quantile(Y, QUANTILE_LEVELS)
    quantile_grid = np.unique(quantile_grid)
    quantile_grid = quantile_grid[quantile_grid > 0]

    diagnostics = []

    for tau in quantile_grid:
        G_hat = predict_lognormal_survival(
            censor_fit, X, tau
        )

        eligible_fraction = np.mean(G_hat >= 0.5)

        diagnostics.append({
            "tau_candidate": float(tau),
            "eligible_fraction": float(eligible_fraction)
        })

    diagnostic = pd.DataFrame(diagnostics)

    eligible = diagnostic[
        diagnostic["eligible_fraction"] >= 0.90
    ]

    if eligible.empty:
        raise RuntimeError(
            "No horizon satisfies the 90% / 0.5 criterion."
        )

    tau = float(eligible["tau_candidate"].max())

    return tau, diagnostic


def main():
    summaries = []

    for scenario in SCENARIOS:
        for n_cal in N_CAL_VALUES:

            folder = BASE / scenario / f"ncal_{n_cal}"
            train_file = folder / "train.csv"

            train = pd.read_csv(train_file)

            # Weibull event-time AFT: Delta=1 denotes an event.
            event_fit = fit_weibull_aft(
                train, train["Delta"].to_numpy()
            )

            # Lognormal censoring AFT: 1-Delta denotes censoring.
            censor_event = 1 - train["Delta"].to_numpy()
            censor_fit = fit_lognormal_aft(
                train, censor_event
            )

            tau, diagnostic = select_horizon(
                train, censor_fit
            )

            X = design_matrix(train)

            # Conditional 10th percentile of Weibull event time.
            m_hat = (
                np.exp(X @ event_fit["beta"])
                * (-np.log(0.9))**(1.0 / event_fit["shape"])
            )

            G_hat_tau = predict_lognormal_survival(
                censor_fit, X, tau
            )

            summary = {
                "scenario": scenario,
                "n_cal": n_cal,
                "n_train": len(train),
                "tau": tau,
                "eligible_fraction_at_tau": float(
                    np.mean(G_hat_tau >= 0.5)
                ),
                "mean_m_hat": float(np.mean(m_hat)),
                "median_m_hat": float(np.median(m_hat)),
                "event_shape_hat": event_fit["shape"],
                "censor_sigma_hat": censor_fit["sigma"],
                "event_aft_converged": event_fit["converged"],
                "censor_aft_converged": censor_fit["converged"],
                "event_gradient_norm": event_fit["gradient_norm"],
                "censor_gradient_norm": censor_fit["gradient_norm"],
                "event_nll": event_fit["negative_log_likelihood"],
                "censor_nll": censor_fit["negative_log_likelihood"]
            }

            summaries.append(summary)

            diagnostic.to_csv(
                OUT / f"{scenario}_ncal_{n_cal}_tau_grid.csv",
                index=False
            )

            print(
                f"{scenario:12s} n_cal={n_cal:4d} "
                f"tau={tau:.6f} "
                f"eligible={summary['eligible_fraction_at_tau']:.3f} "
                f"event_shape={event_fit['shape']:.4f} "
                f"censor_sigma={censor_fit['sigma']:.4f} "
                f"event_converged={event_fit['converged']} "
                f"censor_converged={censor_fit['converged']}"
            )

    result = pd.DataFrame(summaries)
    result.to_csv(
        OUT / "horizon_selection_summary.csv",
        index=False
    )

    print("\nDGP 2 HORIZON SELECTION SUMMARY")
    print(result.round(5).to_string(index=False))
    print(f"\nSaved to: {OUT.resolve()}")


if __name__ == "__main__":
    main()
