"""Shared evaluation helpers."""

from __future__ import annotations

from typing import Dict

from sklearn.metrics import accuracy_score, classification_report, f1_score


def print_report(y_true, y_pred, *, name: str) -> Dict[str, float]:
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    print(f"\n=== {name} ===")
    print(f"Accuracy: {acc:.4f}  Macro-F1: {macro_f1:.4f}")
    print(classification_report(y_true, y_pred, digits=4))

    # Add per-class F1 for MLflow (e.g., f1_access, f1_network, ...).
    report = classification_report(y_true, y_pred, digits=4, output_dict=True, zero_division=0)
    per_class_f1: Dict[str, float] = {}
    for label, row in report.items():
        if label in {"accuracy", "macro avg", "weighted avg"}:
            continue
        if isinstance(row, dict) and "f1-score" in row:
            safe_label = str(label).strip().replace(" ", "_").replace("/", "_")
            per_class_f1[f"f1_{safe_label}"] = float(row["f1-score"])

    return {"accuracy": float(acc), "macro_f1": float(macro_f1), **per_class_f1}
