# ACTG 175 Application

This directory contains the Python code for reproducing the real-data application in Section 6 of:

Nyangweso, H. N. and Wang, H. *Conformal lower predictive bounds for right-censored survival data under bounded departures from independent censoring.*

## 1. Requirements

The application was developed and executed using Python 3.10.22.

The principal dependencies are:

| Package | Version |
|---|---:|
| NumPy | 1.26.4 |
| pandas | 2.3.3 |
| SciPy | 1.13.1 |
| Matplotlib | 3.9.2 |
| lifelines | 0.30.0 |

Install the dependencies using:

```bash
pip install -r actg175/requirements.txt
```

Run all scripts from the repository root.

## 2. Data

The application uses the publicly available AIDS Clinical Trials Group (ACTG) Study 175 dataset from the UCI Machine Learning Repository.

Dataset: https://archive.ics.uci.edu/dataset/890/aids+clinical+trials+group+study+175

The dataset contains 2,139 participants used in the analysis.

Download the original dataset and save it as:

`actg175/data/ACTG175_original.csv`

The participant-level dataset is not redistributed in this repository.

## 3. Reproducing the analysis

### Step 1. Prepare the data

```bash
python actg175/src/prepare_data.py
```

This generates the analysis dataset containing 17 baseline predictors and the observed follow-up and event indicators.

Continuous predictors are transformed where necessary, categorical variables are indicator-encoded, and predictor standardisation is performed separately within each training sample during model fitting.

### Step 2. Generate the random partitions

```bash
python actg175/src/create_splits.py
```

The script generates 200 reproducible random partitions, allocating participants to training (50%), calibration (25%) and test (25%) samples.

### Step 3. Run the ACTG 175 analysis

```bash
python actg175/src/21_run_actg175_200_splits.py
```

The analysis fits a log-normal accelerated failure-time model for event-time prediction and a Cox proportional hazards model for the censoring reference distribution.

For each split, the truncation horizon is selected using training data only. Sensitivity-robust conformal lower prediction bounds are calculated at:

Γ = {1, 1.5, 2, 3, 4, 6}.

The script generates:

- `results/actg175_individual_bounds_reconstructed.csv`
- `results/actg175_bounds_reconstructed.csv`
- `results/actg175_diagnostics_reconstructed.csv`

### Step 4. Calculate patient-level sensitivity tipping points

```bash
python actg175/src/17_patient_tipping_points.py
python actg175/src/18_unique_patient_tipping_points.py
```

The analyses consider clinical lower-bound thresholds of 180, 365 and 730 days.

### Step 5. Generate figures and supplementary results

```bash
python actg175/src/19_plot_patient_tipping_points.py
python actg175/src/20_combined_tipping_and_split_stability.py
```

These scripts generate the patient-level tipping-point figures, horizon-sensitivity comparisons, split-stability analyses and associated supplementary tables.

## 4. Model and analysis specifications

- Event-time prediction: log-normal accelerated failure-time model.
- Censoring reference: Cox proportional hazards model.
- Censoring indicator: 1 minus the observed event indicator.
- Calibration: sensitivity-robust weighted conformal procedure.
- Nominal coverage: 90%.
- Random partitions: 200.
- Sensitivity parameters: 1, 1.5, 2, 3, 4 and 6.
- Primary horizon-selection threshold: 0.5.
- Primary clinical tipping-point threshold: 365 days.

The prediction algorithm is implemented in `actg175/src/prediction_procedures.py`.

## 5. Reproducibility

The 200 random partitions use fixed, split-specific random seeds. Model fitting, horizon selection and calibration are performed independently within each partition.

Generated data, intermediate results and figures are written to the `actg175/results/` directory. They are not included in the repository.

## 6. Citation

If you use this code, please cite the associated manuscript:

Nyangweso, H. N. and Wang, H. *Conformal lower predictive bounds for right-censored survival data under bounded departures from independent censoring.*

## 7. Contact

Hong Wang  
School of Mathematics and Statistics  
Central South University  
Email: wh@csu.edu.cn

## 8. Horizon-threshold sensitivity analysis

The horizon-selection rule was additionally evaluated using
thresholds of 0.4 and 0.6, alongside the primary threshold of 0.5.

Run the following commands from the repository root:

    python actg175/src/21_run_actg175_200_splits.py --threshold 0.4
    python actg175/src/21_run_actg175_200_splits.py --threshold 0.5
    python actg175/src/21_run_actg175_200_splits.py --threshold 0.6

Each execution generates separate individual-level predictions,
aggregate summaries and split-level diagnostics.

The threshold-specific outputs are saved in the ACTG results
directory with suffixes c04, c05 and c06, respectively.

The original analysis was verified against all 200 splits
for each of the three horizon thresholds.

## 9. Horizon-sensitivity figures and Table B3

Run:

    python actg175/src/22_plot_actg175_horizon_sensitivity.py

This generates:

- Figure 3: Aggregate sensitivity of lower prediction bounds
  to the horizon-selection threshold.
- Figure 5: Individual-level paired sensitivity to the
  horizon-selection threshold.
- Table B3: Sensitivity of aggregate lower prediction
  bounds to the horizon-selection threshold.

The figures are saved in PDF and PNG formats.
Table B3 is saved in CSV and LaTeX formats.

The analysis compares horizon-selection thresholds
c = 0.4, 0.5 and 0.6 across six sensitivity parameters.

