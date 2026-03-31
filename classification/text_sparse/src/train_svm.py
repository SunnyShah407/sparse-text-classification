"""Linear SVM (LinearSVC) with TF-IDF features."""

from __future__ import annotations

import argparse
from pathlib import Path

from data_loader import load_tickets, train_val_split
from evaluate import print_report
from model_io import save_model
from pipelines import make_linear_svm_tfidf_pipeline
from tracking import log_metrics, log_model_artifact, log_params, mlflow_run


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Linear SVM text classifier.")
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional path to save trained pipeline (.joblib).",
    )
    p.add_argument("--data", type=Path, default=None, help="Optional CSV path override.")
    p.add_argument("--test-size", type=float, default=0.25, help="Holdout fraction.")
    p.add_argument("--random-state", type=int, default=42, help="Split RNG seed.")
    svm_mode = p.add_mutually_exclusive_group()
    svm_mode.add_argument("--svm-dual", action="store_true", help="Set LinearSVC dual=True (default).")
    svm_mode.add_argument("--svm-primal", action="store_true", help="Set LinearSVC dual=False (primal).")
    p.add_argument("--experiment", type=str, default="text_sparse", help="MLflow experiment name.")
    p.add_argument("--run-name", type=str, default="linear_svm_tfidf", help="MLflow run name.")
    p.add_argument("--tracking-uri", type=str, default=None, help="Optional MLflow tracking URI.")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    dual = False if args.svm_primal else True
    with mlflow_run(
        experiment=args.experiment,
        run_name=args.run_name,
        tracking_uri=args.tracking_uri,
        tags={"model_family": "linear_svm"},
    ):
        df = load_tickets(args.data)
        X_train, X_test, y_train, y_test = train_val_split(
            df, test_size=args.test_size, random_state=args.random_state
        )
        pipe = make_linear_svm_tfidf_pipeline(dual=dual, random_state=args.random_state)
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        metrics = print_report(y_test, y_pred, name="Linear SVM (TF-IDF + LinearSVC)")

        log_params(
            {
                "data_path": str(args.data) if args.data else "DEFAULT",
                "test_size": args.test_size,
                "random_state": args.random_state,
                "svm_dual": dual,
            }
        )
        log_metrics(metrics)

        if args.out:
            save_model(pipe, args.out)
            print(f"Saved model to: {args.out}")
            log_model_artifact(args.out)


if __name__ == "__main__":
    main()
