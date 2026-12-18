import numpy as np


ALPHA = 0.10


def sensitivity_weights(G, gamma):
    """
    Calculate the lower and upper sensitivity weights.

    w_minus = 1 + (1-G)/(Gamma*G)
    w_plus  = 1 + Gamma*(1-G)/G
    """
    G = np.asarray(G, dtype=float)

    if np.any(~np.isfinite(G)) or np.any((G <= 0) | (G >= 1)):
        raise ValueError("Reference probabilities must lie strictly between 0 and 1.")

    if gamma < 1 or not np.isfinite(gamma):
        raise ValueError("Gamma must be finite and at least 1.")

    odds_inverse = (1.0 - G) / G

    w_minus = 1.0 + odds_inverse / gamma
    w_plus = 1.0 + gamma * odds_inverse

    return w_minus, w_plus


def algorithm1_lower_bound(
    scores,
    G_cal,
    G_test_tau,
    m_test,
    tau,
    gamma,
    alpha=ALPHA,
    clip_calibration=False
):
    """
    Implement Algorithm 1 for one test observation.

    Parameters
    ----------
    scores : array
        Calibration scores V_i = m_hat(X_i) - Tbar_i
        for observed truncated outcomes.
    G_cal : array
        G0*(Tbar_i | X_i) for the corresponding calibration observations.
    G_test_tau : float
        G0*(tau | X_test) for the test observation.
    m_test : float
        Estimated conditional 0.1-quantile for the test observation.
    tau : float
        Truncation horizon.
    gamma : float
        Sensitivity parameter.
    alpha : float
        Miscoverage level.
    clip_calibration : bool
        If True, clip calibration weights at their 90th percentile.
        The test-individual weight is not clipped.

    Returns
    -------
    Dictionary containing the lower bound and diagnostics.
    """
    scores = np.asarray(scores, dtype=float)
    G_cal = np.asarray(G_cal, dtype=float)

    if scores.ndim != 1 or G_cal.ndim != 1:
        raise ValueError("scores and G_cal must be one-dimensional.")

    if len(scores) != len(G_cal):
        raise ValueError("scores and G_cal must have equal lengths.")

    if len(scores) == 0:
        return {
            "lower_bound": 0.0,
            "lambda_hat": np.inf,
            "n_calibration": 0,
            "n_clipped": 0,
            "clip_threshold": np.nan
        }

    if not (0 < alpha < 1):
        raise ValueError("alpha must lie between 0 and 1.")

    if tau <= 0 or m_test < 0:
        raise ValueError("tau must be positive and m_test nonnegative.")

    if not (0 < G_test_tau < 1):
        raise ValueError("G_test_tau must lie strictly between 0 and 1.")

    w_minus, w_plus = sensitivity_weights(G_cal, gamma)

    clip_threshold = np.nan
    n_clipped = 0

    if clip_calibration:
        # Clip both calibration weight sequences at the 90th
        # percentile of the pooled calibration weights.
        pooled_weights = np.concatenate([w_minus, w_plus])
        clip_threshold = float(np.quantile(pooled_weights, 0.90))

        n_clipped = int(
            np.sum(w_minus > clip_threshold)
            + np.sum(w_plus > clip_threshold)
        )

        w_minus = np.minimum(w_minus, clip_threshold)
        w_plus = np.minimum(w_plus, clip_threshold)

    # The test-individual contribution remains unmodified.
    _, W_test_plus = sensitivity_weights(
        np.array([G_test_tau]), gamma
    )
    W_test_plus = float(W_test_plus[0])

    # Aggregate tied scores so that every observation satisfying
    # V_i <= lambda is included at each candidate lambda.
    unique_scores, inverse = np.unique(scores, return_inverse=True)

    grouped_w_minus = np.bincount(
        inverse, weights=w_minus
    )
    grouped_w_plus = np.bincount(
        inverse, weights=w_plus
    )

    cumulative_lower = np.cumsum(grouped_w_minus)
    cumulative_upper = np.cumsum(grouped_w_plus)
    total_upper = np.sum(grouped_w_plus)

    # Least-favourable weighted CDF from Equation (9).
    denominator = (
        cumulative_lower
        + total_upper - cumulative_upper
        + W_test_plus
    )

    F_lower = cumulative_lower / denominator

    qualifying = np.flatnonzero(F_lower >= 1.0 - alpha)

    if len(qualifying) == 0:
        lambda_hat = np.inf
        lower_bound = 0.0
    else:
        lambda_hat = float(unique_scores[qualifying[0]])
        lower_bound = min(max(m_test - lambda_hat, 0.0), tau)

    return {
        "lower_bound": float(lower_bound),
        "lambda_hat": float(lambda_hat),
        "n_calibration": int(len(scores)),
        "n_clipped": n_clipped,
        "clip_threshold": clip_threshold
    }


def algorithm1_lower_bounds(
    scores,
    G_cal,
    G_test_tau,
    m_test,
    tau,
    gamma,
    alpha=ALPHA,
    clip_calibration=False
):
    """
    Vectorised Algorithm 1 for multiple test observations.

    Calibration scores and weights are shared across test observations.
    Each test observation receives its own upper sensitivity weight.

    Returns
    -------
    Dictionary containing arrays of lower bounds and lambda estimates,
    together with calibration and clipping diagnostics.
    """
    scores = np.asarray(scores, dtype=float)
    G_cal = np.asarray(G_cal, dtype=float)
    G_test_tau = np.asarray(G_test_tau, dtype=float)
    m_test = np.asarray(m_test, dtype=float)

    if scores.ndim != 1 or G_cal.ndim != 1:
        raise ValueError("scores and G_cal must be one-dimensional.")

    if G_test_tau.ndim != 1 or m_test.ndim != 1:
        raise ValueError("G_test_tau and m_test must be one-dimensional.")

    if len(scores) != len(G_cal):
        raise ValueError("scores and G_cal must have equal lengths.")

    if len(G_test_tau) != len(m_test):
        raise ValueError("G_test_tau and m_test must have equal lengths.")

    if not (0 < alpha < 1):
        raise ValueError("alpha must lie between 0 and 1.")

    if tau <= 0 or np.any(~np.isfinite(m_test)) or np.any(m_test < 0):
        raise ValueError("tau must be positive and m_test finite and nonnegative.")

    if np.any(~np.isfinite(G_test_tau)) or np.any(
        (G_test_tau <= 0) | (G_test_tau >= 1)
    ):
        raise ValueError("G_test_tau values must lie strictly between 0 and 1.")

    if np.any(~np.isfinite(scores)):
        raise ValueError("Calibration scores must be finite.")

    n_test = len(m_test)

    if len(scores) == 0:
        return {
            "lower_bound": np.zeros(n_test),
            "lambda_hat": np.full(n_test, np.inf),
            "n_calibration": 0,
            "n_clipped": 0,
            "clip_threshold": np.nan
        }

    w_minus, w_plus = sensitivity_weights(G_cal, gamma)

    clip_threshold = np.nan
    n_clipped = 0

    if clip_calibration:
        pooled_weights = np.concatenate([w_minus, w_plus])
        clip_threshold = float(np.quantile(pooled_weights, 0.90))

        n_clipped = int(
            np.sum(w_minus > clip_threshold)
            + np.sum(w_plus > clip_threshold)
        )

        w_minus = np.minimum(w_minus, clip_threshold)
        w_plus = np.minimum(w_plus, clip_threshold)

    # Test-individual weights are never clipped.
    _, W_test_plus = sensitivity_weights(G_test_tau, gamma)

    # Aggregate tied calibration scores.
    unique_scores, inverse = np.unique(scores, return_inverse=True)

    grouped_w_minus = np.bincount(inverse, weights=w_minus)
    grouped_w_plus = np.bincount(inverse, weights=w_plus)

    cumulative_lower = np.cumsum(grouped_w_minus)
    cumulative_upper = np.cumsum(grouped_w_plus)
    total_upper = np.sum(grouped_w_plus)

    # Denominator component common to all test observations.
    denominator_base = (
        cumulative_lower + total_upper - cumulative_upper
    )

    # Rows correspond to candidate lambda values; columns to test subjects.
    F_lower = cumulative_lower[:, None] / (
        denominator_base[:, None] + W_test_plus[None, :]
    )

    qualifies = F_lower >= 1.0 - alpha
    has_qualifying = np.any(qualifies, axis=0)

    first_qualifying = np.argmax(qualifies, axis=0)

    lambda_hat = np.full(n_test, np.inf)
    lambda_hat[has_qualifying] = unique_scores[
        first_qualifying[has_qualifying]
    ]

    lower_bound = np.zeros(n_test)
    lower_bound[has_qualifying] = np.minimum(
        np.maximum(
            m_test[has_qualifying] - lambda_hat[has_qualifying],
            0.0
        ),
        tau
    )

    return {
        "lower_bound": lower_bound,
        "lambda_hat": lambda_hat,
        "n_calibration": int(len(scores)),
        "n_clipped": n_clipped,
        "clip_threshold": clip_threshold
    }


def naive_split_conformal_lower_bounds(
    calibration_scores,
    m_test,
    alpha=ALPHA
):
    """
    Naive split-conformal lower prediction bounds using all calibration
    individuals and the untruncated scores m_hat(X_i) - Y_i.

    Uses the finite-sample conformal rank:
        k = ceil((n_cal + 1) * (1 - alpha)).

    If k exceeds the calibration sample size, the threshold is infinite
    and all resulting lower bounds are zero.

    The resulting bounds are not capped at tau.
    """
    calibration_scores = np.asarray(calibration_scores, dtype=float)
    m_test = np.asarray(m_test, dtype=float)

    if calibration_scores.ndim != 1 or m_test.ndim != 1:
        raise ValueError(
            "calibration_scores and m_test must be one-dimensional."
        )

    if not (0 < alpha < 1):
        raise ValueError("alpha must lie between 0 and 1.")

    if np.any(~np.isfinite(calibration_scores)):
        raise ValueError("Calibration scores must be finite.")

    if np.any(~np.isfinite(m_test)) or np.any(m_test < 0):
        raise ValueError("m_test must be finite and nonnegative.")

    n_cal = len(calibration_scores)
    n_test = len(m_test)

    if n_cal == 0:
        lambda_hat = np.inf
    else:
        k = int(np.ceil((n_cal + 1) * (1.0 - alpha)))

        if k > n_cal:
            lambda_hat = np.inf
        else:
            lambda_hat = float(
                np.partition(calibration_scores, k - 1)[k - 1]
            )

    lower_bound = np.maximum(m_test - lambda_hat, 0.0)

    return {
        "lower_bound": lower_bound,
        "lambda_hat": lambda_hat,
        "n_calibration": n_cal,
        "rank": (
            int(np.ceil((n_cal + 1) * (1.0 - alpha)))
            if n_cal > 0 else None
        )
    }
