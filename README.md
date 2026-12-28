# Taif Rainfall Prediction

**Individual research project** · Time-series regression · Saudi Arabia

## Overview

This project investigates how accurately next-day precipitation near Taif can be estimated from recent rainfall and meteorological conditions. It uses hourly ERA5-Land reanalysis data aggregated into daily observations and compares several regression models with simple forecasting baselines.

**Research period:** 2000–2025  
**Forecast horizon:** Next local calendar day  
**Study location:** ERA5-Land grid point near Taif (21.30°N, 40.40°E)  
**Target:** Daily precipitation (mm/day)

## Key results

The final independent test period is 2022–2025 (1,461 days). Random Forest achieved the lowest RMSE among the evaluated models:

| Model | MAE (mm/day) | RMSE (mm/day) | R² |
|---|---:|---:|---:|
| Random Forest | 0.781 | **1.935** | 0.199 |
| Histogram Gradient Boosting | 0.784 | 1.943 | 0.192 |
| Decision Tree | 0.796 | 1.953 | 0.184 |
| Ridge Regression | 0.786 | 1.959 | 0.179 |
| Monthly climatology | 0.971 | 2.133 | 0.026 |
| Always zero | 0.765 | 2.293 | -0.125 |
| Persistence | 0.842 | 2.401 | -0.234 |

The always-zero baseline has slightly lower overall MAE, but performs worse on RMSE and wet-day MAE. This illustrates why evaluating rainfall forecasts with more than one metric is important.

## Methodology

- Aggregated hourly ERA5-Land records into 9,497 complete local days.
- Prepared lagged rainfall and rolling-window features, alongside temperature, dewpoint, relative humidity, pressure, wind, and seasonal features.
- Used chronological partitions to reduce temporal leakage:
  - Training: 2000–2017
  - Validation: 2018–2021
  - Independent test: 2022–2025
- Tuned model hyperparameters using expanding-window time-series cross-validation.
- Compared Ridge Regression, Random Forest, Histogram Gradient Boosting, and a shallow Decision Tree against zero-rain, persistence, and monthly-climatology baselines.
- Evaluated MAE, RMSE, R², and wet-day MAE.

## Important limitations

The results represent a single ERA5-Land grid point near Taif, not direct measurements from a local rain gauge. The test R² of 0.199 indicates that substantial day-to-day rainfall variability remains unexplained. Higher rainfall amounts are often underestimated. The model should not be treated as an operational warning system without validation against ground-station observations and further evaluation of extreme events.

## Research report

The accompanying report, **Rainfall Prediction in Taif Using Regression and Optimization**, documents the dataset, preprocessing, chronological validation design, model comparison, results, decision-tree rules, and limitations.

## Technologies

Python · Pandas · NumPy · Scikit-learn · ERA5-Land · NetCDF · Time-series validation · Regression · Feature engineering

## Author

Shaimaa Sraj Alzahrani  
Taif University

---

*This repository presents an individual research project. Metrics above are transcribed from the project report and should be reproduced from the original notebook and processed dataset before reuse.*
