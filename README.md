# Taif Rainfall Prediction

**Individual research project** · Time-series regression · Saudi Arabia

## Overview

This project investigates next-day precipitation near Taif using daily ERA5-Land reanalysis data from 2000–2025. It compares regression models with simple forecasting baselines using a chronological train/validation/test design.

- **Forecast horizon:** Next local calendar day
- **Study location:** ERA5-Land grid point near Taif (21.30°N, 40.40°E)
- **Target:** Daily precipitation (mm/day)
- **Independent test period:** 2022–2025 (1,461 days)

## Research-reported results

The submitted research report records the following results on the independent test period:

| Model | MAE (mm/day) | RMSE (mm/day) | R² |
|---|---:|---:|---:|
| Random Forest | 0.781 | **1.935** | 0.199 |
| Histogram Gradient Boosting | 0.784 | 1.943 | 0.192 |
| Decision Tree | 0.796 | 1.953 | 0.184 |
| Ridge Regression | 0.786 | 1.959 | 0.179 |
| Monthly climatology | 0.971 | 2.133 | 0.026 |
| Always zero | 0.765 | 2.293 | -0.125 |
| Persistence | 0.842 | 2.401 | -0.234 |

The always-zero baseline has slightly lower overall MAE, but performs worse on RMSE and wet-day MAE. This illustrates why rainfall forecasts should be evaluated using multiple metrics.

## Methodology

- Lagged rainfall and rolling-window rainfall features.
- Temperature, dewpoint, relative humidity, pressure, wind, and seasonal predictors.
- Chronological partitions: training (2000–2017), validation (2018–2021), independent test (2022–2025).
- Models: Ridge Regression, Random Forest, Histogram Gradient Boosting, and Decision Tree.
- Baselines: zero rainfall, persistence, and monthly climatology.
- Metrics: MAE, RMSE, R², and wet-day MAE.

## Repository contents

- `src/train_taif_regression.py`: reconstructed training workflow.
- `requirements.txt`: Python dependencies.

**Dataset and notebook:** The processed dataset (`taif_next_day_rainfall_2000_2025.csv`) and submitted Jupyter notebook are retained in the project workspace but have not yet been added to this GitHub repository. The script expects the CSV at the path supplied with `--data`.

## Run locally

After placing the processed CSV in the repository root:

```bash
pip install -r requirements.txt
python src/train_taif_regression.py --data taif_next_day_rainfall_2000_2025.csv --output taif_results
```

## Reproducibility note

The original training script referenced by the submitted notebook was not available in the retained files. The script in `src/` is a reconstructed implementation based on the notebook, processed dataset, and research report; it is **not** the original source file.

The reconstructed workflow was executed successfully, but its Random Forest test metrics (RMSE 1.946 mm/day, MAE 0.784 mm/day, R² 0.189) differ from the report's values. The report's metrics above are therefore identified separately and are not presented as reproduced by the reconstructed script.

## Limitations

The results represent a single ERA5-Land grid point near Taif, not direct measurements from a local rain gauge. The report's test R² indicates that substantial rainfall variability remains unexplained, and heavier rainfall is often underestimated. Further validation against ground-station observations and evaluation of extreme events are needed before any operational use.

## Author

Shaimaa Sraj Alzahrani · Taif University
