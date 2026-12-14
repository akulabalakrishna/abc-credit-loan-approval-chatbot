"""Tests for src/accuracy_push.py: leakage-safe threshold and band selection, fairness, McNemar, run audit."""
import json

import numpy as np
import pandas as pd
import pytest

import accuracy_push as A
from clean import DataCleaner


@pytest.fixture(scope="module")
def small():
    """2,000 rows of the 80% train part."""
    X, y = A.load_train_part()
    return X.iloc[:2000].reset_index(drop=True), y.iloc[:2000].reset_index(drop=True)


@pytest.mark.parametrize("rich", [False, True])
def test_field_frame_never_uses_gender(small, rich):
    X, _ = small
    Xc = DataCleaner().fit_transform(X)
    Z = A.FieldFrame(rich=rich).fit(Xc).transform(Xc)
    assert "Gender" not in Z.columns and len(Z) == len(X)
    assert set(A.TE_KEYS) <= set(Z.columns) if rich else not set(A.TE_KEYS) & set(Z.columns)


@pytest.mark.parametrize("kind", ["a", "b", "c"])
def test_challenger_pipelines_fit_and_score_unseen_values(small, kind):
    X, y = small
    params = {"iterations": 30} if kind == "c" else {"n_estimators": 30}
    pipe = A.make_pipeline(kind, params).fit(X, y)
    odd = X.iloc[:3].astype(object).copy()
    odd.loc[:, "Pincode"] = ["999999", None, "abc"]
    odd.loc[:, "Model_Description"] = "NEW MODEL"
    odd.loc[:, "Age"] = [None, "41", "x"]
    p = pipe.predict_proba(odd)[:, 1]
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()


def test_target_encoding_is_cross_fitted(small):
    """Training rows get out-of-fold encodings, so fit_transform differs from transform on the same rows."""
    X, y = small
    pre = A.Pipeline(A.preprocess("b"))
    a = pre.fit_transform(X, y)["te_pin6"].to_numpy()
    b = pre.transform(X)["te_pin6"].to_numpy()
    assert not np.allclose(a, b)


def test_t_acc_picks_max_accuracy_lowest_tie():
    y = np.array([0, 0, 0, 0, 1, 1, 0, 1])
    p = np.array([.1, .1, .2, .3, .7, .8, .6, .2])
    r = A.choose_t_acc(y, p)
    assert r["oof_acc"] == pytest.approx(7 / 8)
    assert 0.6 < r["t_acc"] <= 0.7               # declines 0.7 and 0.8 only


def test_t_acc_returns_approve_all_equivalent_when_nothing_beats_it():
    y = np.array([0] * 9 + [1])
    p = np.array([.05] * 7 + [.4, .3, .2])
    r = A.choose_t_acc(y, p)
    assert r["oof_rows_flagged"] == 0 and not r["oof_beats_approve_all"]
    assert r["oof_acc"] == pytest.approx(0.9)


def test_bands_keep_risk_cutoff_and_reach_accuracy_target():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 0.6, 5000)
    y = (rng.uniform(size=5000) < p).astype(int)
    lo = A.risk_threshold(y, p)
    assert np.mean(p[y == 1] >= lo) >= 0.6
    target = 0.8
    b = A.choose_bands(y, p, lo, target)
    assert b["lo"] == lo and b["auto_accuracy"] >= target
    assert b["declines_not_auto_approved"] >= 0.6


def test_mcnemar_exact():
    y = np.array([1] * 10 + [0] * 90)
    pred = np.zeros(100, int)
    pred[:8] = 1                                   # 8 declines caught
    pred[10:12] = 1                                # 2 good applicants declined
    r = A.mcnemar(y, pred)
    assert (r["b_model_only_right"], r["c_approve_all_only_right"]) == (8, 2)
    assert r["p_value"] == pytest.approx(0.109375)
    assert A.mcnemar(y, np.zeros(100, int))["p_value"] == 1.0


def test_verdict_counts_correct_rows():
    assert A.verdict(0.9475, 0.9474, 10000) == "beaten"
    assert A.verdict(0.9474, 0.9474, 10000) == "matched"
    assert A.verdict(0.9, 0.9474, 10000) == "not reached"


def test_frozen_files_unchanged():
    assert A.check_frozen("pytest")["ok"]


@pytest.mark.skipif(not A.RESULTS_PATH.exists() or not A.THRESH_PATH.exists(), reason="accuracy push not run")
def test_run_audit_thresholds_from_oof_and_single_scoring():
    res = json.loads(A.RESULTS_PATH.read_text(encoding="utf-8"))
    th = json.loads(A.THRESH_PATH.read_text(encoding="utf-8"))
    assert res["pseudo_test_scorings"] == 1
    assert res["thresholds_sha256"] == A.sha256(A.THRESH_PATH)
    assert th["source"].startswith("5-fold stratified OOF")
    assert th["models"]["frozen"]["t_risk"] == 0.07
    oof = pd.read_csv(A.OOF_PATH)
    assert len(oof) == 86727 and int(oof.y.sum()) == 4558
    test = pd.read_csv(A.TEST_PATH, dtype={"ID": str})
    split = json.loads((A.ROOT / "data" / "split_ids.json").read_text(encoding="utf-8"))
    assert set(test.ID) == set(split["test_ids"]) and not set(test.ID) & set(split["train_ids"])


@pytest.mark.skipif(not A.MD_PATH.exists(), reason="report not built")
def test_report_numbers_match_results():
    res = json.loads(A.RESULTS_PATH.read_text(encoding="utf-8"))
    md = A.MD_PATH.read_text(encoding="utf-8")
    aa = res["approve_all_accuracy"]
    assert f"{100 * aa:.2f}%" in md
    best = max(res["table"][1:], key=lambda r: r["accuracy"])
    assert best["verdict"].upper() in md
    assert (A.ROOT / "reports" / "figures" / f"{A.FIG_NAME}.png").exists()


CHALLENGER = A.CHALLENGER_DIR / "model.joblib"


@pytest.mark.skipif(not CHALLENGER.exists(), reason="no challenger saved")
def test_predict_default_stays_frozen_and_challenger_matches_saved_scores(tmp_path):
    import predict
    from split import load_pseudo_test
    X, _ = load_pseudo_test()
    X.head(300).to_csv(tmp_path / "in.csv", index=False)
    s_f = predict.main(["--input", str(tmp_path / "in.csv"), "--output", str(tmp_path / "f.csv")])
    s_c = predict.main(["--input", str(tmp_path / "in.csv"), "--output", str(tmp_path / "c.csv"),
                        "--model", "challenger", "--with-band"])
    assert s_f["threshold"] == 0.07                              # default = frozen model, website threshold
    meta = json.loads((A.CHALLENGER_DIR / "metadata.json").read_text(encoding="utf-8"))
    assert s_c["threshold"] == meta["threshold"] and s_c["rows_scored_with_fallback"] == 0
    out = pd.read_csv(tmp_path / "c.csv", dtype={"ID": str}).set_index("ID")
    saved = pd.read_csv(A.TEST_PATH, dtype={"ID": str}).set_index("ID")
    assert np.abs(out.probability_declined - saved.loc[out.index, meta["challenger"]]).max() < 1e-6
    assert set(out.Band) <= {"APPROVE", "REVIEW", "DECLINE"}


@pytest.mark.skipif(not CHALLENGER.exists(), reason="no challenger saved")
def test_challenger_metadata_and_website_untouched():
    meta = json.loads((A.CHALLENGER_DIR / "metadata.json").read_text(encoding="utf-8"))
    assert meta["deployed"] is False and meta["gender_used"] is False
    assert meta["model_sha256"] == A.sha256(CHALLENGER)
    assert meta["pseudo_test"]["roc_auc"] > 0.7836 and meta["pseudo_test"]["pr_auc"] > 0.1843   # frozen pseudo-test
    scorer = (A.ROOT / "app" / "scorer.py").read_text(encoding="utf-8")
    assert "challenger" not in scorer
    assert json.loads((A.ROOT / "models" / "metadata.json").read_text(encoding="utf-8"))["threshold"] == 0.07


@pytest.mark.skipif(not CHALLENGER.exists(), reason="no challenger saved")
def test_accuracy_mode_beats_approve_all_on_pseudo_test(tmp_path):
    """predict.py --model challenger --mode accuracy reproduces the reported 94.756% (20,545 vs 20,542 correct)."""
    import predict
    from split import load_pseudo_test
    X, y = load_pseudo_test()
    X.drop(columns=["Decision"], errors="ignore").to_csv(tmp_path / "in.csv", index=False)
    s = predict.main(["--input", str(tmp_path / "in.csv"), "--output", str(tmp_path / "o.csv"),
                      "--model", "challenger", "--mode", "accuracy"])
    meta = json.loads((A.CHALLENGER_DIR / "metadata.json").read_text(encoding="utf-8"))
    assert s["threshold"] == meta["t_acc"] and s["mode"] == "accuracy"
    out = pd.read_csv(tmp_path / "o.csv", dtype={"ID": str}).set_index("ID")
    truth = pd.Series(np.where(y.values == 1, "DECLINED", "APPROVED"), index=X["ID"].astype(str))
    correct = int((out.loc[truth.index, "Decision"] == truth).sum())
    assert correct > int((truth == "APPROVED").sum())            # strictly above approve-all
    with pytest.raises(SystemExit):                               # frozen accuracy mode == approve-all: refused
        predict.main(["--input", str(tmp_path / "in.csv"), "--output", str(tmp_path / "x.csv"), "--mode", "accuracy"])
