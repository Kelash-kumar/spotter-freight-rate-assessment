# Freight rate prediction

This repository estimates a posted dollar rate per load for the Spotter Machine Learning Engineer assessment. It includes the prediction workflow, development metrics, final predictions, and the fixed-lane December chart.

## 1. Set up

Use Python 3.12. From the repository root, create a virtual environment and install the dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The commands below assume the original assessment attachments are one directory above this repository. Set the data directory and scorer path to the folder containing your copies. The four input CSVs and the original scorer are supplied separately with the assessment.

| Input | Purpose |
| --- | --- |
| `train-test.csv` | Labeled loads from January through October 2025 |
| `validation.csv` | Unlabeled loads from November through December 2025 |
| `validation-predictions-template.csv` | Required IDs and output row order |
| `december-chart-inputs.csv` | One fixed-lane scenario per December date |
| `score.py` | Spotter's format validator and chart generator |

## 2. Train, evaluate, and predict

```powershell
.\.venv\Scripts\python.exe run_assessment.py --data-dir .. --output-dir outputs
```

The workflow scores expanding-window backtests on May, July, August, and September. It then evaluates October and runs a separate October stress test that withholds eight complete cities from training. The reference baseline uses the training median dollars per mile by equipment, multiplied by the shipment distance. Metrics are computed in dollars per load, with MAPE reported in percent.

The two ridge models share splines for load and geographic features and shrinkage for city and lane indicators. The selected model uses historical date indicators during fitting to help separate daily rate levels from within-day market variation. At prediction time it replaces those indicators with a level estimated from the last 75 labeled days. Mean development MAE was $93.40 for this model and $113.68 for the alternative with a market-index spline. October MAE was $104.34, compared with $231.30 for the equipment baseline.

Input medians are computed from each training fold. Blank or nonpositive weights and blank market indexes receive those medians. The model omits the unstable quote signal and uses load IDs only to align outputs. Training screens extreme rates outside $1.20–$4.00 per mile and downweights large residuals after an initial fit. The holdout metrics include every test row.

The final workflow refits on the labeled data through October 31 and generates one rate per validation ID. The workflow also predicts every date in the December scenario with the same fitted model. The scenario's fixed load fields are preserved, city coordinates come from training, and the unavailable market index receives the training median.

## 3. Run Spotter's scorer

```powershell
.\.venv\Scripts\python.exe ../score.py --predictions outputs/validation_predictions.csv --december-predictions outputs/december_predictions.csv --output-dir outputs
```

The scorer verifies IDs, schemas, and rates and generates the chart. Spotter holds the final validation labels and calculates the final accuracy metrics after submission.

## Files

| File | Contents |
| --- | --- |
| `model.py` | Fold-local feature preparation and regularized rate model |
| `run_assessment.py` | Backtests, input checks, final fitting, and prediction export |
| `outputs/evaluation.json` | Development metrics, data audit, and final fit metadata |
| `outputs/validation_predictions.csv` | 12,000 validation predictions in the required format |
| `outputs/december_predictions.csv` | Completed December scenario |
| `outputs/candidate_december.png` | Chart produced by the original scorer |
| `outputs/freight_rate_report.pdf` | Model evaluation and December chart |
