"""Tests for src/clean.py: the cleaner must never crash or drop rows on messy input."""
import numpy as np
import pandas as pd
import pytest

from clean import (CATEGORICAL_COLS, DATA_PATH, ID_COL, MISSING, OTHER, OUTPUT_COLS, DataCleaner,
                   clean, coerce_frame, normalise_text, prepare_training_data, read_raw_csv)


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    """The raw training file, every column as text."""
    return read_raw_csv(DATA_PATH)


@pytest.fixture(scope="module")
def fitted(raw):
    """A cleaner fitted on a 3,000-row training sample, plus that sample."""
    X, y, _ = prepare_training_data(raw.head(3000))
    return DataCleaner().fit(X), X


def _one_row(raw, **overrides) -> pd.DataFrame:
    """One realistic test-set row (no Decision) with some fields overridden."""
    row = raw.drop(columns=["Decision"]).iloc[[0]].copy()
    for k, v in overrides.items():
        row[k] = v
    return row














def test_blank_row_kept_in_transform(raw, fitted):
    cleaner, _ = fitted
    test = raw.drop(columns=["Decision"]).tail(5)          # last raw row is fully blank
    out = clean(test, cleaner)
    assert len(out) == 5 and out.index.equals(test.index)
    assert not out.drop(columns=[ID_COL]).isna().any().any()


def test_blank_row_dropped_in_training_prep(raw):
    X, y, log = prepare_training_data(raw.tail(5))
    assert log["blank_rows_dropped"] == 1 and len(X) == len(y) == 4


def test_rows_and_ids_preserved_full_file(raw, fitted):
    cleaner, _ = fitted
    test = raw.drop(columns=["Decision"])
    out = clean(test, cleaner)
    assert len(out) == len(test)
    assert out[ID_COL].tolist() == test[ID_COL].tolist()


def test_no_nan_in_features(fitted):
    cleaner, X = fitted
    out = cleaner.transform(X)
    assert not out.drop(columns=[ID_COL]).isna().any().any()


def test_125cc_spellings_unified():
    s = normalise_text(pd.Series(["125 CC DISC", "125CC DISC", " 125cc  disc "]))
    assert s.nunique() == 1 and s.iloc[0] == "125CC DISC"




def test_fit_learns_only_from_given_data(raw):
    X, _, _ = prepare_training_data(raw.head(3000))
    a = DataCleaner().fit(X)
    b = DataCleaner().fit(X.assign(Net_salary=X.Net_salary * 10))
    assert a.caps_["Net_salary"] != b.caps_["Net_salary"]
    assert a.n_train_rows_ == len(X)  # fit never drops or adds rows


def test_rare_levels_learned_in_fit(fitted):
    cleaner, X = fitted
    counts = X.Model_Description.value_counts()
    rare = counts[counts < cleaner.rare_min].index
    assert all(r not in cleaner.categories_["Model_Description"] for r in rare)


def test_chatbot_dict_input(fitted):
    cleaner, _ = fitted
    answers = {"Age": "29", "Employment_Type": "sal", "Net_salary": "35,000", "LTV": 80,
               "Loan_Amount": 95000, "Product_Code": "mc", "Pincode": 560002}
    out = clean(answers, cleaner)
    assert len(out) == 1
    assert out.Net_salary.item() == 35000.0 and out.Employment_Type.item() == "SAL"
    assert out.Gender.item() == MISSING and out.Pincode.item() == "560002"


def test_wrong_dtypes_do_not_crash(fitted):
    cleaner, _ = fitted
    weird = pd.DataFrame({"ID": [1, 2], "Age": [np.nan, "forty"], "LTV": ["85.5%", None],
                          "Loan_Amount": [True, "1e5"], "Gender": [1, None], "Pincode": [None, 1.5]})
    out = clean(weird, cleaner)
    assert len(out) == 2 and not out.drop(columns=[ID_COL]).isna().any().any()
    assert set(out[CATEGORICAL_COLS].stack()) <= set().union(*cleaner.categories_.values(), {OTHER, MISSING})


def test_clean_requires_fitted_cleaner(raw):
    with pytest.raises(Exception):
        clean(raw.head(2), DataCleaner())
