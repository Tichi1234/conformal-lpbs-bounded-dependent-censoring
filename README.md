# Conformal Lower Predictive Bounds for Right-Censored Survival Data under Bounded Departures from Independent Censoring

This repository contains the simulation code accompanying the
research on sensitivity analysis for conformal lower prediction
bounds under informative right censoring.

## Overview

The project investigates the finite-sample performance of
sensitivity-weighted conformal lower prediction bounds under
independent and informative censoring.

Two complementary data-generating processes are considered:

- DGP1: Log-normal event times and Weibull-type censoring.
- DGP2: Weibull event times and log-normal censoring.

## Main components

The `src/` directory contains scripts for:

1. Data generation.
2. Censoring reference distribution estimation.
3. Horizon selection.
4. Numerical sensitivity parameter calibration.
5. Prediction procedures.
6. Coverage simulations.
7. Reference estimation diagnostics.
8. Comparative analyses and figure generation.

## Software environment

The simulations were developed and executed using Python 3.10.12.

Principal dependencies:

- NumPy 1.26.4
- pandas 2.2.3
- SciPy 1.13.1
- Matplotlib 3.9.2

Install dependencies using:

```bash
pip install -r requirements.txt
```

## Reproducibility

Scripts should be executed in their documented order.
Simulation outputs and intermediate data are not included
in the initial source-code release.

## Citation

Citation information will be added following publication
of the associated manuscript.

## Contact

For questions concerning the methodology or implementation,
please contact the corresponding author.
