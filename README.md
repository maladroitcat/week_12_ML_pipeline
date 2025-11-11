# Wine Pipeline

This pipeline uses the built-in wine dataset from `sklearn`, trains one logistic regression model, and saves the raw data, splits, model, and metrics so anyone else in class can rerun it.

## What `pipeline.py` does
1. Loads the wine dataset from `sklearn` and writes `data/raw/wine.csv`.
2. Creates an 80/20 stratified split and stores `data/processed/train.csv` and `data/processed/test.csv`.
3. Fits a `StandardScaler + LogisticRegression` pipeline.
4. Saves the model to `artifacts/wine_logreg.joblib` and metrics (accuracy + classification report) to `artifacts/metrics.json`.
5. Prints the test accuracy for easy reference.

## How to run it
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python pipeline.py
```

After it finishes you should see these files:
- `data/raw/wine.csv`
- `data/processed/train.csv`
- `data/processed/test.csv`
- `artifacts/wine_logreg.joblib`
- `artifacts/metrics.json`

## Results to report
My latest run produced:
- Test accuracy: **97.2%**
- Train / test rows: 142 / 36

You can double-check those numbers by opening `artifacts/metrics.json` if you rerun it.

Note: This README.md was formatted with the help of ChatGPT.