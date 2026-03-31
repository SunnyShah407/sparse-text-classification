"""Logistic regression with TF-IDF features."""

from __future__ import annotations

import argparse
from pathlib import Path

from data_loader import load_tickets, train_val_split
from evaluate import print_report
from model_io import save_model
from pipelines import make_logistic_regression_tfidf_pipeline
from tracking import log_metrics, log_model_artifact, log_params, mlflow_run


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Logistic Regression text classifier.")
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional path to save trained pipeline (.joblib).",
    )
    p.add_argument("--data", type=Path, default=None, help="Optional CSV path override.")
    p.add_argument("--test-size", type=float, default=0.25, help="Holdout fraction.")
    p.add_argument("--random-state", type=int, default=42, help="Split RNG seed.")
    p.add_argument("--lr-c", type=float, default=1.0, help="LogReg inverse regularization C.")
    p.add_argument("--lr-max-iter", type=int, default=3000, help="LogReg max_iter.")
    p.add_argument("--lr-solver", type=str, default="saga", help="LogReg solver.")
    p.add_argument("--experiment", type=str, default="text_sparse", help="MLflow experiment name.")
    p.add_argument("--run-name", type=str, default="logreg_tfidf", help="MLflow run name.")
    p.add_argument("--tracking-uri", type=str, default=None, help="Optional MLflow tracking URI.")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    with mlflow_run(
        experiment=args.experiment,
        run_name=args.run_name,
        tracking_uri=args.tracking_uri,
        tags={"model_family": "logistic_regression"},
    ):
        df = load_tickets(args.data)
        X_train, X_test, y_train, y_test = train_val_split(
            df, test_size=args.test_size, random_state=args.random_state
        )
        pipe = make_logistic_regression_tfidf_pipeline(
            C=args.lr_c,
            max_iter=args.lr_max_iter,
            solver=args.lr_solver,
            random_state=args.random_state,
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        metrics = print_report(y_test, y_pred, name="Logistic Regression (TF-IDF)")

        log_params(
            {
                "data_path": str(args.data) if args.data else "DEFAULT",
                "test_size": args.test_size,
                "random_state": args.random_state,
                "lr_C": args.lr_c,
                "lr_max_iter": args.lr_max_iter,
                "lr_solver": args.lr_solver,
            }
        )
        log_metrics(metrics)

        if args.out:
            save_model(pipe, args.out)
            print(f"Saved model to: {args.out}")
            log_model_artifact(args.out)


if __name__ == "__main__":
    main()