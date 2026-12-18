import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

N_DIAGNOSTIC_REPS = 50
OUT = Path("results/reference_fit_diagnostic")
OUT.mkdir(parents=True, exist_ok=True)


def load_module(name, filepath):
    spec = importlib.util.spec_from_file_location(name, filepath)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sim = load_module("coverage_sim_diagnostic", "src/07_run_coverage_simulation.py")
rows = []

for scenario_index, (scenario, theta) in enumerate(sim.SCENARIOS.items()):
    for ncal_index, n_cal in enumerate(sim.N_CAL_VALUES):
        for replicate in range(1, N_DIAGNOSTIC_REPS + 1):

            seed = (
                sim.BASE_SEED
                + scenario_index * 10_000_000
                + ncal_index * 1_000_000
                + replicate
            )
            rng = np.random.default_rng(seed)

            train = sim.dgm.generate_data(sim.N_TRAIN, theta, rng)
            cal = sim.dgm.generate_data(n_cal, theta, rng)
            test = sim.dgm.generate_data(sim.N_TEST, theta, rng)

            censor_fit = sim.aft.fit_lognormal_aft(
                train, 1 - train["Delta"].to_numpy()
            )
            if not censor_fit["converged"]:
                raise RuntimeError(
                    f"Censoring fit failed: {scenario}, "
                    f"n_cal={n_cal}, replicate={replicate}"
                )

            tau, _ = sim.aft.select_horizon(train, censor_fit)

            Y_cal = cal["Y"].to_numpy(dtype=float)
            Delta_cal = cal["Delta"].to_numpy(dtype=int)
            T_bar = np.minimum(Y_cal, tau)
            bar_Delta = (Delta_cal == 1) | (Y_cal >= tau)

            X_cal_design = sim.aft.design_matrix(cal)
            X_test_design = sim.aft.design_matrix(test)

            G_hat_cal = sim.estimated_censoring_survival(
                censor_fit,
                X_cal_design[bar_Delta],
                T_bar[bar_Delta],
            )
            G_hat_test = sim.estimated_censoring_survival(
                censor_fit,
                X_test_design,
                np.full(sim.N_TEST, tau),
            )

            reference_result, G0_interpolator = (
                sim.make_reference_interpolator(theta, tau)
            )

            G0_cal = sim.evaluate_reference(
                G0_interpolator,
                cal["eta"].to_numpy(dtype=float)[bar_Delta],
                T_bar[bar_Delta],
            )
            G0_test = sim.evaluate_reference(
                G0_interpolator,
                test["eta"].to_numpy(dtype=float),
                np.full(sim.N_TEST, tau),
            )

            for sample_type, g_hat, g_exact in [
                ("calibration_times", G_hat_cal, G0_cal),
                ("test_horizon", G_hat_test, G0_test),
            ]:
                eps = 1e-12
                gh = np.clip(g_hat, eps, 1 - eps)
                ge = np.clip(g_exact, eps, 1 - eps)

                logit_error = (
                    np.log(gh / (1 - gh))
                    - np.log(ge / (1 - ge))
                )
                abs_logit_error = np.abs(logit_error)
                probability_error = g_hat - g_exact

                rows.append({
                    "scenario": scenario,
                    "n_cal": n_cal,
                    "replicate": replicate,
                    "tau": float(tau),
                    "gamma_true": float(
                        reference_result["gamma_true_grid"]
                    ),
                    "sample_type": sample_type,
                    "n_comparisons": len(g_hat),
                    "mean_G_hat": float(np.mean(g_hat)),
                    "mean_G0": float(np.mean(g_exact)),
                    "probability_bias": float(
                        np.mean(probability_error)
                    ),
                    "probability_MAE": float(
                        np.mean(np.abs(probability_error))
                    ),
                    "probability_RMSE": float(
                        np.sqrt(np.mean(probability_error ** 2))
                    ),
                    "mean_logit_error": float(np.mean(logit_error)),
                    "median_abs_logit_error": float(
                        np.median(abs_logit_error)
                    ),
                    "p90_abs_logit_error": float(
                        np.quantile(abs_logit_error, 0.90)
                    ),
                    "p95_abs_logit_error": float(
                        np.quantile(abs_logit_error, 0.95)
                    ),
                    "max_abs_logit_error": float(
                        np.max(abs_logit_error)
                    ),
                    "within_odds_factor_1_25": float(
                        np.mean(abs_logit_error <= np.log(1.25))
                    ),
                    "within_odds_factor_1_5": float(
                        np.mean(abs_logit_error <= np.log(1.5))
                    ),
                    "within_odds_factor_2": float(
                        np.mean(abs_logit_error <= np.log(2.0))
                    ),
                })

            if replicate % 10 == 0:
                print(
                    f"Completed {scenario}, n_cal={n_cal}, "
                    f"replicate={replicate}/{N_DIAGNOSTIC_REPS}",
                    flush=True,
                )

replicate_results = pd.DataFrame(rows)
replicate_results.to_csv(
    OUT / "replicate_diagnostics.csv", index=False
)

summary = (
    replicate_results
    .groupby(
        ["scenario", "n_cal", "sample_type"],
        as_index=False
    )
    .agg(
        n_replicates=("replicate", "nunique"),
        mean_tau=("tau", "mean"),
        mean_gamma_true=("gamma_true", "mean"),
        mean_probability_bias=("probability_bias", "mean"),
        mean_probability_MAE=("probability_MAE", "mean"),
        mean_probability_RMSE=("probability_RMSE", "mean"),
        mean_logit_error=("mean_logit_error", "mean"),
        mean_median_abs_logit_error=("median_abs_logit_error", "mean"),
        mean_p90_abs_logit_error=("p90_abs_logit_error", "mean"),
        mean_p95_abs_logit_error=("p95_abs_logit_error", "mean"),
        mean_max_abs_logit_error=("max_abs_logit_error", "mean"),
        within_odds_factor_1_25=("within_odds_factor_1_25", "mean"),
        within_odds_factor_1_5=("within_odds_factor_1_5", "mean"),
        within_odds_factor_2=("within_odds_factor_2", "mean"),
    )
)

summary.to_csv(OUT / "summary.csv", index=False)

print("\nREFERENCE-FIT DIAGNOSTIC SUMMARY")
print(summary.to_string(index=False))
print(f"\nFiles saved in: {OUT}")
