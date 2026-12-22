import numpy as np


def sensitivity_weights(G, gamma):
    """Return lower and upper sensitivity weights for censoring probabilities."""
    G = np.asarray(G, dtype=float)
    gamma = float(gamma)

    if not np.all(np.isfinite(G)) or np.any((G <= 0) | (G > 1)):
        raise ValueError("Censoring probabilities must be finite and in (0, 1].")
    if not np.isfinite(gamma) or gamma < 1:
        raise ValueError("gamma must be finite and at least 1.")

    odds = (1.0 - G) / G
    return 1.0 + odds / gamma, 1.0 + gamma * odds


def algorithm1_lower_bounds(
    calibration_scores,
    G_calibration,
    G_test,
    predicted_test,
    tau,
    alpha=0.10,
    gamma=1.0,
):
    """
    Compute sensitivity-robust conformal lower prediction bounds.

    Calibration scores are m_hat(X_i) - min(Y_i, tau), calculated only
    for calibration subjects eligible under the truncated-time procedure.
    Test censoring probabilities and predictions are individual-specific.
    Calibration weights are not clipped.
    """
    scores = np.asarray(calibration_scores, dtype=float)
    G_cal = np.asarray(G_calibration, dtype=float)
    G_test = np.asarray(G_test, dtype=float)
    m_test = np.asarray(predicted_test, dtype=float)
    tau = float(tau)
    alpha = float(alpha)

    if scores.ndim != 1 or G_cal.ndim != 1:
        raise ValueError("Calibration inputs must be one-dimensional.")
    if len(scores) == 0 or len(scores) != len(G_cal):
        raise ValueError("Calibration scores and probabilities must have equal, positive length.")
    if G_test.ndim != 1 or m_test.ndim != 1 or len(G_test) != len(m_test):
        raise ValueError("Test probabilities and predictions must have equal, one-dimensional lengths.")
    if len(G_test) == 0:
        raise ValueError("At least one test observation is required.")
    if not np.all(np.isfinite(scores)) or not np.all(np.isfinite(m_test)):
        raise ValueError("Scores and test predictions must be finite.")
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("tau must be finite and positive.")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between 0 and 1.")

    w_minus, w_plus = sensitivity_weights(G_cal, gamma)
    _, w_test_plus = sensitivity_weights(G_test, gamma)

    # Aggregate tied calibration scores before evaluating the lower CDF.
    unique_scores, inverse = np.unique(scores, return_inverse=True)
    tied_w_minus = np.bincount(inverse, weights=w_minus)
    tied_w_plus = np.bincount(inverse, weights=w_plus)

    cumulative_w_minus = np.cumsum(tied_w_minus)
    remaining_w_plus = np.cumsum(tied_w_plus[::-1])[::-1] - tied_w_plus

    bounds = np.zeros(len(m_test), dtype=float)
    thresholds = np.full(len(m_test), np.inf, dtype=float)

    for j, test_weight in enumerate(w_test_plus):
        denominator = (
            cumulative_w_minus
            + remaining_w_plus
            + test_weight
        )
        lower_cdf = cumulative_w_minus / denominator
        qualifying = np.flatnonzero(lower_cdf >= 1.0 - alpha)

        if qualifying.size:
            threshold = unique_scores[qualifying[0]]
            thresholds[j] = threshold
            bounds[j] = np.clip(m_test[j] - threshold, 0.0, tau)

    return bounds, thresholds
