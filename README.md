# Taif Rainfall Prediction

**Individual research project** · Time-series regression · Taif, Saudi Arabia

A machine-learning study exploring next-day rainfall prediction near Taif using daily ERA5-Land reanalysis data spanning 2000–2025.

## Research snapshot

| Item | Details |
|---|---|
| Study area | Taif, Saudi Arabia |
| Data period | 2000–2025 |
| Forecast horizon | Next day |
| Independent test period | 2022–2025 |
| Target | Daily precipitation (mm/day) |
| Best reported model | Random Forest |

## Reported test results

The research report records the following independent-test metrics:

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | 0.781 | **1.935** | 0.199 |
| Histogram Gradient Boosting | 0.784 | 1.943 | 0.192 |
| Decision Tree | 0.796 | 1.953 | 0.184 |
| Ridge Regression | 0.786 | 1.959 | 0.179 |

*Units for MAE and RMSE are mm/day.*

## Visual results

### Model comparison
![Model comparison](results/figures/01_model_comparison.png)

### Actual vs. predicted rainfall
![Actual vs predicted](results/figures/02_actual_vs_predicted.png)

### Monthly test-period rainfall
![Monthly rainfall](results/figures/03_monthly_test_rainfall.png)

### Decision tree
![Decision tree](results/figures/05_decision_tree.png)

## Methodology

- Temporal feature engineering using lagged rainfall and rolling-window summaries.
- Weather predictors including temperature, dewpoint, humidity, pressure, and wind.
- Chronological train, validation, and independent test partitions.
- Regression models: Random Forest, Histogram Gradient Boosting, Decision Tree, and Ridge Regression.
- Baselines and multiple evaluation metrics, including wet-day performance.

## Repository structure

```text
.
├── data/
│   └── taif_next_day_rainfall_2000_2025.csv
├── notebooks/
│   └── Taif_Rainfall_Prediction.ipynb
├── report/
│   └── Taif_Rainfall_Prediction_Report.pdf
├── results/
│   ├── figures/
│   ├── metrics/
│   └── predictions/
├── src/
│   ├── train_taif_regression.py
│   └── reconstructed_train_taif_regression.py
├── docs/
├── requirements.txt
└── README.md
```

## Run the reconstructed workflow

Install dependencies:

```bash
pip install -r requirements.txt
```

Run:

```bash
python src/reconstructed_train_taif_regression.py --data data/taif_next_day_rainfall_2000_2025.csv --output results/generated
```

## Reproducibility note

The submitted notebook, dataset, and research report are included in this repository. The uploaded training script is kept separately from the reconstructed workflow so their provenance is clear. The reconstructed implementation produced slightly different metrics from those reported in the research report; reported and reconstructed results must not be treated as identical.

## Limitations

The analysis uses an ERA5-Land grid point near Taif rather than a dense network of local rain gauges. The modest test R² indicates that considerable day-to-day rainfall variability remains unexplained. Further validation against ground observations and focused evaluation of heavy-rain events are needed before operational use.

## Author

**Shaimaa Sraj Alzahrani**  
Taif University
