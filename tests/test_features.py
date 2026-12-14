"""Tests for the Day 4 feature engineering, lookups and model pipeline (src/features.py)."""
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold, cross_val_score

from clean import DataCleaner, prepare_training_data, read_raw_csv
from features import (CANDIDATES, FeatureBuilder, brake_type, build_lookups, emi, engine_cc, features_for,
                      is_bs6, is_electric, load_lookups, lookup_price, lookup_tier, make_model_pipeline,
                      save_lookups)
from split import load_split, train_part

FAST = dict(n_estimators=40, learning_rate=0.1, num_leaves=15, min_child_samples=20, random_state=42, verbose=-1)


@pytest.fixture(scope="module")
def sample():
    """4,000 raw training rows from the train part (never the pseudo-test part) and their labels."""
    X, y, _ = prepare_training_data(read_raw_csv())
    X, y = train_part(X, y, load_split())
    X = X.sample(4000, random_state=0)
    return X, y.loc[X.index]


@pytest.fixture(scope="module")
def cleaned(sample):
    """The sample after DataCleaner."""
    X, _ = sample
    return DataCleaner().fit(X).transform(X)


def test_vehicle_parsing_including_mojibake():
    names = pd.Series(["NTORQ 125 DISC � RACE EDITION BSVI", "TVS IQUBE S C45", "TVS RAIDER DISC BSVI",
                       "TVS XL 100 HD ITS BSVI", "JUPITER BSVI - AOL", "APACHE RTR 160 2V RM DRUM BSVI", "OTHER"])
    assert engine_cc(names).tolist()[:6] == [125, 0, 125, 100, 110, 160] and np.isnan(engine_cc(names).iloc[6])
    assert brake_type(names).tolist() == ["DISC", "UNKNOWN", "DISC", "UNKNOWN", "UNKNOWN", "DRUM", "UNKNOWN"]
    assert is_bs6(names).tolist() == [1, 0, 1, 1, 1, 1, 0]
    assert is_electric(names).tolist() == [0, 1, 0, 0, 0, 0, 0]


def test_emi_matches_textbook_formula():
    # 1,00,000 at 12% p.a. (1% a month) for 24 months -> 4,707.35
    assert emi(100_000, 0.12, 24) == pytest.approx(4707.35, abs=0.01)
    assert emi(24_000, 0.0, 24) == pytest.approx(1000.0)


def test_price_ltv_identity_and_derived_loan(cleaned):
    fb = FeatureBuilder(tuple(CANDIDATES), "pin3_cat").fit(cleaned)
    f = fb.transform(cleaned)
    assert np.allclose(f.vehicle_price * f.LTV / 100, f.Loan_Amount)
    assert np.allclose(f.vehicle_price - f.down_payment, f.Loan_Amount)
    fb.set_params(price_source="lookup")
    g = fb.transform(cleaned)
    assert g.LTV.between(1, 100).all() and (g.Loan_Amount > 0).all()
    assert np.allclose(g.vehicle_price, f.model_price)




def test_lookups_learned_only_from_fit_rows(cleaned):
    a, b = cleaned.iloc[:2000], cleaned.iloc[2000:]
    only_b = set(b.Pincode) - set(a.Pincode) - {"MISSING"}
    lk = FeatureBuilder().fit(a).lookups_
    assert only_b and not (only_b & set(lk["pin_tier"].index))
    assert lk["n_rows"] == 2000




def test_question_dependencies():
    assert "LTV" not in features_for(["down_payment"]) and "down_payment" in features_for(["down_payment"])
    assert {"LTV", "Loan_Amount", "vehicle_price"} <= set(features_for(["vehicle", "down_payment"]))
    assert "loan_to_income" not in features_for(["salary", "down_payment"])
    assert "loan_to_income" in features_for(["salary", "down_payment", "vehicle"])
    assert "Gender" not in features_for(None) and "gender" not in CANDIDATES
    assert features_for(["pincode"], "drop") == ["tier_rank"]
    with pytest.raises(ValueError):
        features_for(["shoe_size"])


def test_key_numeric_features_have_no_nan(cleaned):
    f = FeatureBuilder().fit(cleaned).transform(cleaned)
    cols = ["Loan_Amount", "LTV", "vehicle_price", "down_payment", "Net_salary", "loan_to_income", "emi_to_income",
            "Age", "model_price"]
    assert not f[cols].isna().any().any()
    assert len(f) == len(cleaned) and f.index.equals(cleaned.index)


def test_pipeline_cv_uses_feature_builder(sample):
    X, y = sample
    pipe = make_model_pipeline(["vehicle", "down_payment", "pincode"], "pin3_te", lgbm_params=FAST)
    assert list(pipe.named_steps) == ["clean", "features", "encode", "model"]
    cv = StratifiedKFold(3, shuffle=True, random_state=42)
    auc = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc")
    assert auc.mean() > 0.55


def test_target_encoding_is_cross_fitted(sample):
    X, y = sample
    pre = make_model_pipeline(["pincode"], "pin_te", lgbm_params=FAST)[:-1]
    train_view = pre.fit_transform(X, y)["pin_te"]        # out-of-fold encodings (what the model trains on)
    refit_view = pre.transform(X)["pin_te"]               # full-fit encodings (what new rows get)
    assert not np.allclose(train_view.to_numpy(), refit_view.to_numpy())
