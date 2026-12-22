# Conformal Lower Predictive Bounds for Right-Censored Survival Data under Bounded Departures from Independent Censoring

This repository contains the simulation and real-data application code accompanying:

**Nyangweso, H. N. and Wang, H.** *Conformal lower predictive bounds for right-censored survival data under bounded departures from independent censoring.* Submitted manuscript.

The study develops sensitivity-robust conformal lower predictive bounds (LPBs) for right-censored survival data under bounded departures from conditionally independent censoring.

## Repository contents

- `src/`: Simulation scripts for Section 5.
- `actg175/`: ACTG 175 application scripts for Section 6.
- `tests/`: Validation and diagnostic scripts.
- `extract_*.py`: Scripts for generating selected manuscript tables.

## 1. Simulation study (Section 5)

### Software environment

Python 3.10.12.

Principal dependencies:

| Package | Version |
|---|---:|
| NumPy | 1.26.4 |
| pandas | 2.2.3 |
| SciPy | 1.13.1 |
| Matplotlib | 3.9.2 |

Install dependencies:

```bash
pip install -r requirements.txt
```

### DGP1: Log-normal event times and Weibull-type censoring

Run from the repository root:

```bash
python src/01_generate_data.py
python src/03_fit_aft_select_tau.py
python src/04_pilot_true_gamma.py
python src/05_validate_horizon_gamma.py
python src/07_run_coverage_simulation.py
python src/08_diagnose_reference_fit.py
python src/09_pair_reference_error_coverage.py
python src/10_plot_main_results.py
```

### DGP2: Weibull event times and log-normal censoring

```bash
python src/14_run_coverage_simulation_dgp2.py
python src/15_plot_dgp2_results.py
```

The DGP2 simulation runner calls the required supporting data-generation, reference-distribution and horizon-selection procedures internally.

### Comparative analyses and manuscript tables

```bash
python src/16_plot_comparative_results.py
python src/17_plot_combined_figure6.py
python src/18_plot_merged_coverage_tradeoff.py
python src/19_compare_clipped_unclipped.py

python extract_coverage_table.py
python extract_informativeness_table.py
python extract_reference_difference_table.py
```

These scripts generate the comparative figures and selected simulation tables reported in the manuscript.

The simulation scripts use fixed random seeds. The full simulation design uses 500 replicates per setting.

For a short execution test, use the `--reps 2` option where supported. Full table and figure generation requires the complete simulation results.

## 2. ACTG 175 application (Section 6)

The real-data application has a separate software environment and set of dependencies.

See [`actg175/README.md`](actg175/README.md) for the complete instructions.

### Software environment

Python 3.10.22.

Principal dependencies:

| Package | Version |
|---|---:|
| NumPy | 1.26.4 |
| pandas | 2.3.3 |
| SciPy | 1.13.1 |
| Matplotlib | 3.9.2 |
| lifelines | 0.30.0 |

Install using:

```bash
pip install -r actg175/requirements.txt
```

The ACTG 175 workflow includes data preparation, 200 reproducible random partitions, log-normal AFT event-time modelling, Cox censoring-reference estimation, sensitivity-robust conformal calibration and patient-level tipping-point analyses.

The ACTG 175 dataset must be obtained independently from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/890/aids+clinical+trials+group+study+175). Participant-level data are not redistributed in this repository.

## 3. Reproducibility and data availability

Simulation outputs, intermediate files, participant-level data and generated figures are not included in the repository.

All analyses should be executed from the repository root unless otherwise specified.

The scripts create their output directories when required.

## 4. Citation

If you use this code, please cite the associated manuscript:

Nyangweso, H. N. and Wang, H. *Conformal lower predictive bounds for right-censored survival data under bounded departures from independent censoring.*

Full publication details will be added following publication.

## 5. Contact

**Hong Wang**  
School of Mathematics and Statistics  
Central South University  
Email: wh@csu.edu.cn

