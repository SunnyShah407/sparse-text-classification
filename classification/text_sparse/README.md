## Text sparse classification (with MLflow tracking)

This mini-project trains simple sparse text classifiers to route IT helpdesk tickets (`text` → `category`).

### Setup

From repo root:

```bash
pip install -r requirements.txt
```

### Train (and log runs to MLflow)

Run from `classification/text_sparse/src` so imports resolve:

```bash
cd classification/text_sparse/src

# Naive Bayes
python train_naive_bayes.py --nb-alpha 0.1 --out ../models/nb_a0.1.joblib

# Logistic Regression
python train_logistic_regression.py --lr-c 1.0 --lr-max-iter 3000 --out ../models/lr_c1.joblib

# Linear SVM
python train_svm.py --out ../models/svm.joblib
```

All of the above will:
- print accuracy + macro-F1 + full classification report
- (optionally) save a `.joblib` pipeline if you pass `--out`
- log params/metrics + the saved model as an MLflow artifact (when MLflow is installed)

Useful shared flags:
- `--data path/to.csv`
- `--test-size 0.25`
- `--random-state 42`
- `--experiment text_sparse`
- `--run-name <name>`
- `--tracking-uri <uri>` (optional)

### View runs

From repo root:

```bash
mlflow ui
```

Then open the MLflow UI (it prints the local URL in the terminal), select the `text_sparse` experiment, and compare runs by params/metrics.

### Predict using a saved model

```bash
cd classification/text_sparse/src
python predict.py --model ../models/nb_a0.1.joblib --text "VPN not connecting from home"
```

