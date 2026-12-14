"""Tests for the Day 5 training module (src/train.py) and the saved model artefacts."""
import json

import numpy as np
import pandas as pd
import pytest

import train as T
from split import load_split

FAST = dict(n_estimators=30, learning_rate=0.1, num_leaves=15)


@pytest.fixture(scope="module")
def data():
    """3,000 rows of the train part (never the pseudo-test part), index reset."""
    X, y = T.load_train()
    idx = X.sample(3000, random_state=0).index
    return X.loc[idx].reset_index(drop=True), y.loc[idx].reset_index(drop=True)


@pytest.mark.parametrize("model", ["dummy", "logreg", "rf", "lgbm", "catboost"])
def test_every_model_pipeline_fits_and_scores(data, model):
    X, y = data
    params = FAST if model == "lgbm" else None
    pipe = T.build_pipeline(model, "weights", params)
    if model == "rf":
        pipe.set_params(model__n_estimators=30)
    if model == "catboost":
        pipe.set_params(model__iterations=30)
    pipe.fit(X.iloc[:2500], y.iloc[:2500])
    p = pipe.predict_proba(X.iloc[2500:])[:, 1]
    assert len(p) == 500 and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    assert list(pipe.named_steps)[:2] == ["clean", "features"]


def test_choose_prefers_simpler_within_one_sd():
    df = pd.DataFrame({"key": ["none", "weights"], "pr_auc_mean": [0.150, 0.152],
                       "pr_auc_sd": [0.01, 0.01]})
    assert T.choose(df, "test", ["none", "weights"]) == "none"
    df.loc[1, "pr_auc_mean"] = 0.20
    assert T.choose(df, "test", ["none", "weights"]) == "weights"


def test_latency_helper_returns_finite_stats(data):
    X, y = data
    pipe = T.build_pipeline("lgbm", "weights", FAST).fit(X, y)
    lat = T.latency_per_row(pipe, X, n=30, warmup=3, batch=100)
    assert all(np.isfinite(v) and v > 0 for v in lat.values())
    assert lat["model_ms_p95"] < lat["ms_p95"]


def test_split_never_mixes_train_and_pseudo_test():
    s = load_split()
    assert not set(s["train_ids"]) & set(s["test_ids"])
    assert (s["n_train"], s["n_test"]) == (86_727, 21_682)


@pytest.mark.skipif(not T.META_PATH.exists(), reason="run python src/train.py first")
def test_metadata_separates_evaluated_and_final_model():
    """Day 5 trained on the 80% part (scored once on the pseudo-test); Day 9 retrained on 100% (v1.2.0)."""
    meta = json.loads(T.META_PATH.read_text(encoding="utf-8"))
    for key in ["model_version", "created", "features", "params", "training_data", "versions", "required_inputs",
                "latency_ms", "threshold", "bands"]:
        assert key in meta
    if meta["model_version"] >= "1.2.0":                     # after src/retrain_full.py
        ev = meta["evaluated_model"]
        assert (ev["n_train"], meta["training_data"]["n_train"]) == (86_727, 108_409)
        assert ev["cv"]["roc_auc_mean"] >= 0.76 and meta["cv_100pct"]["roc_auc"] >= 0.76
        assert ev["pseudo_test"]["n"] == 21_682 and meta["cv_100pct"]["recall"] >= 0.60
    else:                                                     # Day 5-8 state
        assert meta["training_data"]["n_train"] == 86_727 and meta["cv"]["roc_auc_mean"] >= 0.76


@pytest.mark.skipif(not T.MODEL_PATH.exists(), reason="run python src/train.py first")
def test_saved_model_scores_a_chatbot_answer_dict():
    import joblib
    model = joblib.load(T.MODEL_PATH)
    from real_cases import cases
    from dialogue import Dialogue
    import scorer
    for answers in cases().values():
        d=Dialogue()
        for answer in answers: d.answer(answer)
        row=scorer.build_row(d.answers)
        assert set(row)==set(T.REQUIRED_INPUTS)
        p=model.predict_proba(pd.DataFrame([row]))[:,1]
        assert p.shape==(1,) and 0<p[0]<1


def test_frozen_artifact_hashes():
    hashes = json.loads((T.ROOT / "reports/frozen_artifact_hashes.json").read_text(encoding="utf-8"))
    for name, expected in hashes.items():
        assert T.sha256(T.MODELS_DIR / name) == expected, name
