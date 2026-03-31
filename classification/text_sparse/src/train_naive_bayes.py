"""Baseline: Multinomial Naive Bayes on count vectors."""

from __future__ import annotations

import argparse
from pathlib import Path

from data_loader import load_tickets, train_val_split
from evaluate import print_report
from model_io import save_model
from pipelines import make_naive_bayes_pipeline
from tracking import log_metrics, log_model_artifact, log_params, mlflow_run


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Naive Bayes text classifier.")
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional path to save trained pipeline (.joblib).",
    )
    p.add_argument("--data", type=Path, default=None, help="Optional CSV path override.")
    p.add_argument("--test-size", type=float, default=0.25, help="Holdout fraction.")
    p.add_argument("--random-state", type=int, default=42, help="Split RNG seed.")
    p.add_argument("--nb-alpha", type=float, default=0.1, help="MultinomialNB alpha.")
    p.add_argument("--experiment", type=str, default="text_sparse", help="MLflow experiment name.")
    p.add_argument("--run-name", type=str, default="naive_bayes", help="MLflow run name.")
    p.add_argument("--tracking-uri", type=str, default=None, help="Optional MLflow tracking URI.")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    with mlflow_run(
        experiment=args.experiment,
        run_name=args.run_name,
        tracking_uri=args.tracking_uri,
        tags={"model_family": "naive_bayes"},
    ):
        df = load_tickets(args.data)
        X_train, X_test, y_train, y_test = train_val_split(
            df, test_size=args.test_size, random_state=args.random_state
        )
        pipe = make_naive_bayes_pipeline(alpha=args.nb_alpha)
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        metrics = print_report(y_test, y_pred, name="Naive Bayes (CountVectorizer + MultinomialNB)")

        log_params(
            {
                "data_path": str(args.data) if args.data else "DEFAULT",
                "test_size": args.test_size,
                "random_state": args.random_state,
                "nb_alpha": args.nb_alpha,
            }
        )
        log_metrics(metrics)

        if args.out:
            save_model(pipe, args.out)
            print(f"Saved model to: {args.out}")
            log_model_artifact(args.out)


if __name__ == "__main__":
    main()
