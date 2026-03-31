"""Train and compare Naive Bayes, Logistic Regression, and SVM on the same split."""

from __future__ import annotations

from typing import List, Tuple

from data_loader import load_tickets, train_val_split
from evaluate import print_report
from pipelines import (
    make_linear_svm_tfidf_pipeline,
    make_logistic_regression_tfidf_pipeline,
    make_naive_bayes_pipeline,
)


def main() -> None:
    df = load_tickets()
    X_train, X_test, y_train, y_test = train_val_split(df)
    print(
        "Use case: IT helpdesk ticket routing (text -> queue category).\n"
        f"Dataset rows: {len(df)} | Holdout fraction: 25%\n"
    )
    models = [
        ("Naive Bayes (CountVectorizer + MultinomialNB)", make_naive_bayes_pipeline()),
        ("Logistic Regression (TF-IDF)", make_logistic_regression_tfidf_pipeline()),
        ("Linear SVM (TF-IDF + LinearSVC)", make_linear_svm_tfidf_pipeline()),
    ]
    summary: List[Tuple[str, float, float]] = []
    for name, pipe in models:
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        m = print_report(y_test, y_pred, name=name)
        summary.append((name, m["accuracy"], m["macro_f1"]))
    print("\n=== Summary (holdout) ===")
    for name, acc, f1 in summary:
        print(f"{acc:.4f} acc | {f1:.4f} macro-F1 | {name}")


if __name__ == "__main__":
    main()
