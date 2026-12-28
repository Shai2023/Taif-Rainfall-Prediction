# Reproducibility and file inventory

## Current GitHub files

- `README.md`: project summary, reported results, and reproducibility status.
- `src/train_taif_regression.py`: reconstructed implementation based on the retained notebook, processed data, and report.
- `requirements.txt`: Python dependencies.

## Source materials retained in the project workspace

The original research materials are available in the working project files:

- `Taif_Rainfall_Prediction.ipynb` — submitted notebook.
- `taif_next_day_rainfall_2000_2025.csv` — processed daily dataset.
- `Taif_Rainfall_Prediction_Report1.pdf` — research report.
- `taif_results/` — model metrics, test predictions, decision-tree rules, and plots.

These binary/source artifacts have not yet been committed to this repository. They should be uploaded as-is before the repository is described as fully reproducible.

## Important distinction

The original training script referenced by the notebook was not present among the retained source files. The script in `src/` is reconstructed and should not be represented as the original code. Its output is close to, but not identical with, the report's metrics.

## Suggested repository layout

```text
.
├── data/
│   └── taif_next_day_rainfall_2000_2025.csv
├── notebooks/
│   └── Taif_Rainfall_Prediction.ipynb
├── report/
│   └── Taif_Rainfall_Prediction_Report.pdf
├── results/
│   ├── model_metrics.csv
│   ├── test_predictions.csv
│   └── figures/
├── src/
│   └── train_taif_regression.py
├── requirements.txt
└── README.md
```
