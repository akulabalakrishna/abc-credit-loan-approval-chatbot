"""Pseudo-test split shared by every day from Day 4 on.

A stratified 20% of the cleaned training rows (``random_state=42``) is set aside
as a pseudo-test set and saved by ID in ``data/split_ids.json``. Feature
selection (Day 4) and model selection (Day 5) use only the 80% train part; the
pseudo-test part is scored once, at the end.

Run from the project root to create (or re-check) the split:
    python src/split.py
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from clean import ID_COL, RANDOM_STATE, ROOT, prepare_training_data, read_raw_csv

SPLIT_PATH = ROOT / "data" / "split_ids.json"
TEST_SIZE = 0.20


def make_split(X: pd.DataFrame, y: pd.Series, path: Path = SPLIT_PATH) -> dict:
    """Stratified 80/20 split by ID; saved to ``path`` and returned as a dict."""
    if X[ID_COL].duplicated().any():
        raise ValueError("IDs must be unique to save a split by ID.")
    tr, te = train_test_split(X.index, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    split = {
        "created": date.today().isoformat(),
        "rule": f"sklearn train_test_split(test_size={TEST_SIZE}, stratify=y, random_state={RANDOM_STATE}) "
                "on prepare_training_data(read_raw_csv()) rows",
        "n_train": int(len(tr)), "n_test": int(len(te)),
        "declined_train": int(y.loc[tr].sum()), "declined_test": int(y.loc[te].sum()),
        "train_ids": X.loc[tr, ID_COL].astype(str).tolist(),
        "test_ids": X.loc[te, ID_COL].astype(str).tolist(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split), encoding="utf-8")
    return split


def load_split(path: Path = SPLIT_PATH) -> dict:
    """Read the saved split (raises if it has not been created yet)."""
    if not path.exists():
        raise FileNotFoundError(f"No split at {path}; run python src/split.py first.")
    return json.loads(path.read_text(encoding="utf-8"))


def train_part(X: pd.DataFrame, y: pd.Series, split: dict | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Return only the 80% train rows and assert that no pseudo-test ID leaks in."""
    split = split or load_split()
    ids = X[ID_COL].astype(str)
    mask = ids.isin(set(split["train_ids"]))
    Xtr, ytr = X.loc[mask], y.loc[mask]
    assert not Xtr[ID_COL].astype(str).isin(set(split["test_ids"])).any(), "pseudo-test ID in train part"
    assert len(Xtr) == split["n_train"], "train part size differs from the saved split"
    return Xtr, ytr


def load_pseudo_test() -> tuple[pd.DataFrame, pd.Series]:
    """Read the saved internal holdout without altering the split or evaluation."""
    X, y, _ = prepare_training_data(read_raw_csv())
    ids = set(load_split()["test_ids"])
    mask = X[ID_COL].astype(str).isin(ids)
    assert mask.sum() == len(ids)
    return X.loc[mask].reset_index(drop=True), y.loc[mask].reset_index(drop=True)


def main() -> None:
    """Create the split (or verify an existing one reproduces exactly) and print its sizes."""
    X, y, _ = prepare_training_data(read_raw_csv())
    old = load_split() if SPLIT_PATH.exists() else None
    new = make_split(X, y)
    if old is not None:
        assert old["test_ids"] == new["test_ids"], "split is not reproducible"
    print(f"train {new['n_train']:,} rows ({new['declined_train']:,} declined, "
          f"{100 * new['declined_train'] / new['n_train']:.2f}%) | pseudo-test {new['n_test']:,} rows "
          f"({new['declined_test']:,} declined, {100 * new['declined_test'] / new['n_test']:.2f}%) -> {SPLIT_PATH}")


if __name__ == "__main__":
    main()
