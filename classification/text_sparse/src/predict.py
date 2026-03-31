"""Load a saved model and predict category for ticket text."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

from model_io import load_model


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Predict IT helpdesk ticket category from text.")
    p.add_argument(
        "--model",
        required=True,
        type=Path,
        help="Path to a saved .joblib model (created by train_* scripts with --out).",
    )
    p.add_argument(
        "--text",
        action="append",
        required=True,
        help="Ticket text to classify. Repeat --text for multiple inputs.",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    model = load_model(args.model)
    texts: List[str] = [str(t) for t in args.text]
    preds = model.predict(texts)
    for t, pred in zip(texts, preds):
        print(f"{pred}\t{t}")


if __name__ == "__main__":
    main()

