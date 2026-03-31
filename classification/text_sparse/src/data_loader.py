"""Load and split the IT helpdesk ticket dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import pandas as pd
from sklearn.model_selection import train_test_split

DEFAULT_DATA_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "it_helpdesk_tickets.csv"
)


def load_tickets(csv_path: Optional[Union[Path, str]] = None) -> pd.DataFrame:
    path = Path(csv_path) if csv_path else DEFAULT_DATA_PATH
    df = pd.read_csv(path)
    if "text" not in df.columns or "category" not in df.columns:
        raise ValueError("CSV must contain 'text' and 'category' columns.")
    df = df.dropna(subset=["text", "category"])
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 0]
    return df.reset_index(drop=True)


def train_val_split(
    df: pd.DataFrame,
    test_size: float = 0.25,
    random_state: int = 42,
):
    return train_test_split(
        df["text"],
        df["category"],
        test_size=test_size,
        random_state=random_state,
        stratify=df["category"],
    )
