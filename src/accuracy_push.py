"""Accuracy push: can an honest model beat the approve-all accuracy (94.74%) on the pseudo-test?

Stages (run from the project root):
    python src/accuracy_push.py tune     # 80% train part only: Optuna (OOF log-loss), OOF probabilities,
                                         # every threshold and band cut-off -> reports/accuracy_push_*.json/csv
    python src/accuracy_push.py score    # fit finals on the 80% part, score the pseudo-test ONCE (guarded)
    python src/accuracy_push.py report   # tables, figure 26, reports/accuracy_push.md (no fitting, no scoring)
    python src/accuracy_push.py all      # the three stages in order

Leakage rules
* Every model, encoder, Optuna objective, threshold (t_acc, risk-mode t) and band cut-off is chosen on
  5-fold stratified out-of-fold (OOF) predictions of the 80% train part (random_state=42).
* The thresholds file is written by ``tune`` before ``score`` runs; ``score`` refuses to run twice unless
  ``--rescore`` is passed, and records how many times the pseudo-test was scored.
* The "best challenger" is fixed by OOF log-loss before the pseudo-test is scored.

Frozen files (models/*, data/*, app/scorer.py, app/policy.py, src/clean.py, src/features.py) are only read;
their SHA-256 is checked at the start and the end of every stage.

Challengers (Gender is never a feature):
    a  LightGBM, log-loss, no class weights, the 14 raw fields (Pincode as a number);
    b  LightGBM, same, plus OOF target encoding (Pincode 6/4/3 digits, Model_Description, Make_Code),
       LTV x Loan_Amount, Loan / salary, vehicle price, age band and missing flags;
    c  CatBoost on the fields of b (its ordered target statistics replace the target encoder);
    d  simple average of the two challengers with the lowest OOF log-loss.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from datetime import date
from pathlib import Path

import joblib
import lightgbm
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import binomtest
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, f1_score,
                             log_loss, matthews_corrcoef, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import TargetEncoder
from sklearn.utils.validation import check_is_fitted

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from clean import MISSING, RANDOM_STATE, REPORTS, ROOT, DataCleaner  # noqa: E402
from features import AGE_BINS  # noqa: E402

MODELS = ROOT / "models"
CHALLENGER_DIR = MODELS / "challenger"
FROZEN_HASHES = REPORTS / "frozen_artifact_hashes.json"
EXTRA_FROZEN = ["data/training_data.csv", "data/split_ids.json", "data/predictions_pseudo_test.csv",
                "app/scorer.py", "app/policy.py", "src/clean.py", "src/features.py"]
EXTRA_HASHES = REPORTS / "accuracy_push_frozen_extra.json"
TUNING_PATH = REPORTS / "accuracy_push_tuning.json"
OOF_PATH = REPORTS / "accuracy_push_oof.csv"
THRESH_PATH = REPORTS / "accuracy_push_thresholds.json"
TEST_PATH = REPORTS / "accuracy_push_test_scores.csv"
RESULTS_PATH = REPORTS / "accuracy_push.json"
MD_PATH = REPORTS / "accuracy_push.md"
LOG_PATH = REPORTS / "accuracy_push_run_output.txt"
CHECKPOINTS = REPORTS / "accuracy_push_checkpoints"
ATTEMPTS_PATH = REPORTS / "accuracy_push_scoring_attempts.txt"
FIG_NAME = "26_accuracy_push"

FROZEN_T = 0.07
RECALL_TARGET = 0.60
GRID = np.round(np.arange(0.01, 1.0 + 1e-9, 0.0025), 4)
FOLDS = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
B_BOOT = 2000

RAW_NUM = ["Age", "Loan_Amount", "LTV", "Net_salary"]
LOW_CARD_CAT = ["Qualifications", "Employment_Type", "Product_Code", "Resident_Type", "Final_Tier",
                "Model_Variant", "PAST_LOANS_ACTIVE"]
RAW_CAT = LOW_CARD_CAT + ["Make_Code", "Model_Description"]
FLAGS = ["Age_is_missing", "Loan_Amount_is_missing", "LTV_is_missing", "Net_salary_is_missing",
         "Age_outside_policy"]
TE_KEYS = ["te_pin6", "te_pin4", "te_pin3", "te_model", "te_make"]
LABELS = {"frozen": "Frozen LightGBM (5 questions)", "a": "a. LightGBM, 14 raw fields",
          "b": "b. LightGBM + target encoding", "c": "c. CatBoost, rich fields", "d": "d. Average of best two"}
LOG: list[str] = []


def say(*parts) -> None:
    """Print a line and keep it for the run log."""
    line = " ".join(str(p) for p in parts)
    print(line, flush=True)
    LOG.append(line)


def flush_log(stage: str) -> None:
    """Append this stage's printed lines to reports/accuracy_push_run_output.txt."""
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(f"\n===== {stage} | {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n" + "\n".join(LOG) + "\n")
    LOG.clear()


# --------------------------------------------------------------------------- #
# Frozen-file guard
# --------------------------------------------------------------------------- #
def sha256(path: Path) -> str:
    """SHA-256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_frozen(when: str) -> dict:
    """Compare models/* with reports/frozen_artifact_hashes.json and the other frozen files with the snapshot
    taken on the first run (created then). Raises on any mismatch."""
    expected = json.loads(FROZEN_HASHES.read_text(encoding="utf-8"))
    bad = [k for k, v in expected.items() if sha256(MODELS / k) != v]
    extra_now = {p: sha256(ROOT / p) for p in EXTRA_FROZEN}
    if EXTRA_HASHES.exists():
        extra_then = json.loads(EXTRA_HASHES.read_text(encoding="utf-8"))
        bad += [p for p, v in extra_then.items() if extra_now.get(p) != v]
    else:
        EXTRA_HASHES.write_text(json.dumps(extra_now, indent=2) + "\n", encoding="utf-8")
    if bad:
        raise SystemExit(f"FROZEN FILE MISMATCH ({when}): {bad} - stopping.")
    say(f"[{when}] frozen hashes OK: {len(expected)} model files + {len(extra_now)} other frozen files")
    return {"model_files": len(expected), "other_files": len(extra_now), "ok": True}


# --------------------------------------------------------------------------- #
# Transformers (fitted inside the Pipeline, so inside every CV fold)
# --------------------------------------------------------------------------- #
class FieldFrame(BaseEstimator, TransformerMixin):
    """Model fields from DataCleaner output. Gender is never returned.

    rich=False: the 14 raw fields (4 numeric, 9 categorical as strings, Pincode as a number).
    rich=True : the low-cardinality categoricals and numerics, missing flags, LTV x Loan_Amount, Loan / salary,
                vehicle price, age band, and string keys for target encoding (Pincode 6/4/3 digits,
                Model_Description, Make_Code) named ``te_*``.
    Stateless; fit only records the output columns.
    """

    def __init__(self, rich: bool = False):
        self.rich = rich

    def fit(self, X, y=None):
        """Record the output columns."""
        self.columns_ = list(self.transform_frame(X.head(2)).columns)
        return self

    def transform_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        """Build the field frame (no fitted state needed)."""
        f = pd.DataFrame(index=X.index)
        for c in RAW_NUM:
            f[c] = X[c].astype("float64")
        pin = X["Pincode"].astype(str)
        known = pin != MISSING
        f["pincode_num"] = pd.to_numeric(pin.where(known), errors="coerce")
        cats = LOW_CARD_CAT if self.rich else RAW_CAT
        for c in cats:
            f[c] = X[c].astype(str)
        if self.rich:
            for c in FLAGS:
                f[c] = X[c].astype("int8")
            sal = X["Net_salary"].where(X["Net_salary_is_missing"] == 0)
            f["ltv_x_loan"] = X["LTV"] * X["Loan_Amount"] / 100.0
            f["loan_to_salary"] = X["Loan_Amount"] / sal
            f["vehicle_price"] = X["Loan_Amount"] / (X["LTV"] / 100.0)
            f["age_band"] = pd.cut(X["Age"], AGE_BINS, labels=False).astype("float64")
            f["te_pin6"] = pin
            f["te_pin4"] = pin.str[:4].where(known, MISSING)
            f["te_pin3"] = pin.str[:3].where(known, MISSING)
            f["te_model"] = X["Model_Description"].astype(str)
            f["te_make"] = X["Make_Code"].astype(str)
        assert "Gender" not in f.columns
        return f

    def transform(self, X) -> pd.DataFrame:
        """Field frame with the columns recorded in fit."""
        check_is_fitted(self, "columns_")
        return self.transform_frame(X)[self.columns_]


class CategoryCaster(BaseEstimator, TransformerMixin):
    """Cast string columns to pandas Categorical with the training levels (unseen -> NaN) for LightGBM."""

    def fit(self, X, y=None):
        """Learn the levels of every object column."""
        self.levels_ = {c: sorted(X[c].astype(str).unique()) for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])}
        return self

    def transform(self, X) -> pd.DataFrame:
        """Categorical columns with fixed levels."""
        check_is_fitted(self, "levels_")
        X = X.copy()
        for c, lv in self.levels_.items():
            v = X[c].astype(str)
            X[c] = pd.Categorical(v.where(v.isin(lv)), categories=lv)
        return X


class ToCatBoost(BaseEstimator, TransformerMixin):
    """String categoricals without NaN, as CatBoost expects; records the categorical column names."""

    def fit(self, X, y=None):
        """Record which columns are categorical."""
        self.cat_cols_ = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
        return self

    def transform(self, X) -> pd.DataFrame:
        """Fill missing categorical values with 'NA'."""
        check_is_fitted(self, "cat_cols_")
        X = X.copy()
        for c in self.cat_cols_:
            X[c] = X[c].astype(object).where(X[c].notna(), "NA").astype(str)
        return X


class AverageEnsemble(BaseEstimator, ClassifierMixin):
    """Simple average of the DECLINED probabilities of fitted (or to-be-fitted) member pipelines."""

    def __init__(self, members=None):
        self.members = members

    def fit(self, X, y):
        """Fit a clone of every member on the same rows."""
        self.members_ = [copy.deepcopy(m).fit(X, y) for m in self.members]   # CatBoost cannot be sklearn-cloned
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X) -> np.ndarray:
        """Mean of the members' probabilities."""
        check_is_fitted(self, "members_")
        p = np.mean([m.predict_proba(X)[:, 1] for m in self.members_], axis=0)
        return np.column_stack([1 - p, p])

    def predict(self, X) -> np.ndarray:
        """Class at 0.5 (decisions use the stored thresholds instead)."""
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# --------------------------------------------------------------------------- #
# Pipelines
# --------------------------------------------------------------------------- #
LGBM_BASE = dict(objective="binary", random_state=RANDOM_STATE, verbose=-1, subsample_freq=1,
                 deterministic=True, force_col_wise=True, n_jobs=8)


def target_encoder() -> ColumnTransformer:
    """Cross-fitted (cv=5) target encoding of the te_* keys; other columns pass through unchanged."""
    te = TargetEncoder(target_type="binary", cv=5, shuffle=True, random_state=RANDOM_STATE)
    return ColumnTransformer([("te", te, TE_KEYS)], remainder="passthrough",
                             verbose_feature_names_out=False).set_output(transform="pandas")


def preprocess(kind: str) -> list:
    """Pipeline steps before the estimator for challenger a, b or c."""
    steps = [("clean", DataCleaner()), ("fields", FieldFrame(rich=kind != "a"))]
    if kind == "a":
        steps.append(("cast", CategoryCaster()))
    elif kind == "b":
        steps += [("te", target_encoder()), ("cast", CategoryCaster())]
    elif kind == "c":
        steps.append(("cb", ToCatBoost()))
    else:
        raise ValueError(kind)
    return steps


def make_estimator(kind: str, params: dict, cat_cols=None):
    """LightGBM (a, b) or CatBoost (c), log-loss objective, no class weights."""
    if kind in ("a", "b"):
        return LGBMClassifier(**{**LGBM_BASE, **params})
    from catboost import CatBoostClassifier
    return CatBoostClassifier(**{"loss_function": "Logloss", "random_seed": RANDOM_STATE, "verbose": 0,
                                 "allow_writing_files": False, "thread_count": -1, **params},
                              cat_features=cat_cols)


def make_pipeline(kind: str, params: dict) -> Pipeline:
    """Full sklearn Pipeline (clean -> fields -> encode -> model) for a challenger."""
    cat_cols = None
    if kind == "c":
        cat_cols = [c for c in RAW_CAT if c in LOW_CARD_CAT] + TE_KEYS
    return Pipeline(preprocess(kind) + [("model", make_estimator(kind, params, cat_cols))])


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_train_part() -> tuple[pd.DataFrame, pd.Series]:
    """80% train part (asserts no pseudo-test ID), in the same row order as reports/oof_predictions.csv."""
    from train import load_train
    return load_train()


def load_test_part() -> tuple[pd.DataFrame, pd.Series]:
    """The 21,682-row pseudo-test (only called by the score stage)."""
    from split import load_pseudo_test
    return load_pseudo_test()


# --------------------------------------------------------------------------- #
# Tuning on OOF log-loss
# --------------------------------------------------------------------------- #
def fold_cache(kind: str, X: pd.DataFrame, y: pd.Series) -> list[dict]:
    """Per outer fold: preprocessing fitted on the fold's training rows; inner stratified 85/15 split of those
    rows for early stopping. The held-out fold is never seen by any fitted step."""
    cache = []
    for tr, te in FOLDS.split(X, y):
        pre = Pipeline(preprocess(kind))
        Ztr = pre.fit_transform(X.iloc[tr], y.iloc[tr])
        Zte = pre.transform(X.iloc[te])
        ytr = y.iloc[tr]
        i_fit, i_es = train_test_split(np.arange(len(Ztr)), test_size=0.15, stratify=ytr,
                                       random_state=RANDOM_STATE)
        cache.append({"Ztr": Ztr, "ytr": ytr, "Zte": Zte, "te": te, "Zfit": Ztr.iloc[i_fit],
                      "yfit": ytr.iloc[i_fit], "Zes": Ztr.iloc[i_es], "yes": ytr.iloc[i_es],
                      "cat_cols": getattr(pre[-1], "cat_cols_", None)})
    return cache


def suggest(trial: optuna.Trial, kind: str) -> dict:
    """Search spaces: LightGBM (a, b) and CatBoost (c)."""
    if kind in ("a", "b"):
        return {"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 8, 128, log=True),
                "min_child_samples": trial.suggest_int("min_child_samples", 20, 600, log=True),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
                "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 0.5),
                "cat_smooth": trial.suggest_float("cat_smooth", 1, 100, log=True),
                "min_data_per_group": trial.suggest_int("min_data_per_group", 20, 300, log=True)}
    return {"depth": trial.suggest_int("depth", 4, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 30, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.1, 10, log=True),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 1, 200, log=True)}


def fit_early_stopped(kind: str, params: dict, c: dict):
    """Fit on the inner 85% with early stopping (100 rounds, log-loss) on the inner 15%; return (model, iters)."""
    if kind in ("a", "b"):
        m = LGBMClassifier(**{**LGBM_BASE, **params, "n_estimators": 3000, "metric": "binary_logloss"})
        m.fit(c["Zfit"], c["yfit"], eval_set=[(c["Zes"], c["yes"])],
              callbacks=[lightgbm.early_stopping(100, verbose=False)])
        return m, int(m.best_iteration_)
    m = make_estimator("c", {**params, "iterations": 3000}, c["cat_cols"])
    m.fit(c["Zfit"], c["yfit"], eval_set=(c["Zes"], c["yes"]), early_stopping_rounds=100)
    return m, int(m.get_best_iteration()) + 1


def tune(kind: str, X, y, n_trials: int, timeout: float) -> dict:
    """Minimise mean 5-fold OOF log-loss with TPE (seed 42) + median pruning; return the best configuration."""
    t0 = time.perf_counter()
    cache = fold_cache(kind, X, y)
    say(f"  [{kind}] fold cache built in {time.perf_counter() - t0:.0f}s; features: {list(cache[0]['Zte'].columns)}")

    def objective(trial: optuna.Trial) -> float:
        params = suggest(trial, kind)
        losses, iters = [], []
        for i, c in enumerate(cache):
            m, it = fit_early_stopped(kind, params, c)
            losses.append(log_loss(y.iloc[c["te"]], m.predict_proba(c["Zte"])[:, 1]))
            iters.append(it)
            trial.report(float(np.mean(losses)), i)
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("best_iters", iters)
        return float(np.mean(losses))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1))
    t1 = time.perf_counter()

    def progress(st, tr):
        if tr.number % 5 == 4 or tr.number == 0:
            say(f"  [{kind}] trial {tr.number + 1:3d}: best OOF log-loss {st.best_value:.5f} | "
                f"{time.perf_counter() - t1:.0f}s")

    study.optimize(objective, n_trials=n_trials, timeout=timeout, callbacks=[progress])
    best = study.best_trial
    n_est = int(round(np.median(best.user_attrs["best_iters"]) / 0.85))
    params = dict(best.params)
    params["n_estimators" if kind in ("a", "b") else "iterations"] = n_est
    states = pd.Series([t.state.name for t in study.trials]).value_counts().to_dict()
    say(f"  [{kind}] {len(study.trials)} trials {states}; best mean fold log-loss {best.value:.5f}; "
        f"trees {n_est}; {time.perf_counter() - t0:.0f}s total")
    return {"kind": kind, "params": params, "best_cv_logloss": float(best.value), "n_trials": len(study.trials),
            "trial_states": states, "seconds": round(time.perf_counter() - t0, 1), "cache": cache}


def oof_from_cache(kind: str, params: dict, cache: list[dict], n: int) -> np.ndarray:
    """OOF probabilities of the final configuration: per fold, fit on all of that fold's training rows."""
    p = np.zeros(n)
    for c in cache:
        m = make_estimator(kind, params, c["cat_cols"])
        m.fit(c["Ztr"], c["ytr"])
        p[c["te"]] = m.predict_proba(c["Zte"])[:, 1]
    return p


def frozen_oof(X, y) -> np.ndarray:
    """OOF probabilities of the frozen recipe (models/model_80pct.joblib), recomputed with the same 5 folds and
    checked against the saved reports/oof_predictions.csv column 'none'."""
    import train as T
    best = json.loads(T.BEST_PARAMS_PATH.read_text(encoding="utf-8"))
    p = np.zeros(len(X))
    for tr, te in T.FOLDS.split(X, y):
        p[te] = T.build_pipeline("lgbm", "none", T.final_params(best)).fit(X.iloc[tr], y.iloc[tr]) \
            .predict_proba(X.iloc[te])[:, 1]
    saved = pd.read_csv(REPORTS / "oof_predictions.csv")
    assert (saved["y"].values == y.values).all(), "saved OOF rows are not in load_train() order"
    diff = float(np.abs(saved["none"].values - p).max())
    say(f"  [frozen] recomputed OOF vs saved reports/oof_predictions.csv: max |diff| = {diff:.2e}")
    assert diff < 1e-6, "frozen OOF does not reproduce"
    return p


# --------------------------------------------------------------------------- #
# Thresholds and bands (OOF only)
# --------------------------------------------------------------------------- #
def accuracy_curve(y: np.ndarray, p: np.ndarray, grid=GRID) -> np.ndarray:
    """Accuracy of 'DECLINED if p >= t' for every t in grid."""
    y = np.asarray(y)
    return np.array([np.mean((p >= t) == (y == 1)) for t in grid])


def recall_curve(y: np.ndarray, p: np.ndarray, grid=GRID) -> np.ndarray:
    """DECLINED recall of 'DECLINED if p >= t' for every t in grid."""
    pos = p[np.asarray(y) == 1]
    return np.array([np.mean(pos >= t) for t in grid])


def choose_t_acc(y, p, grid=GRID) -> dict:
    """Threshold with the highest OOF accuracy; ties go to the lowest t (most declines caught)."""
    acc = accuracy_curve(y, p, grid)
    i = int(np.flatnonzero(acc >= acc.max() - 1e-12)[0])
    aa = float(1 - np.mean(y))
    return {"t_acc": float(grid[i]), "oof_acc": float(acc[i]), "oof_approve_all": aa,
            "oof_rows_flagged": int((p >= grid[i]).sum()), "oof_beats_approve_all": bool(acc[i] > aa),
            "oof_max_p": float(p.max()), "oof_rows_ge_05": int((p >= 0.5).sum())}


def risk_threshold(y, p, target: float = RECALL_TARGET, grid=GRID) -> float:
    """Largest grid threshold whose OOF DECLINED recall is still >= target."""
    rec = recall_curve(y, p, grid)
    return float(grid[np.flatnonzero(rec >= target)[-1]])


def band_stats(y, p, lo: float, hi: float) -> dict:
    """Approve p < lo, decline p >= hi, review in between: coverage, auto-decided accuracy, volumes."""
    y = np.asarray(y)
    approve, decline = p < lo, p >= hi
    review = ~(approve | decline)
    auto = approve | decline
    correct = (approve & (y == 0)) | (decline & (y == 1))
    n = len(y)
    return {"lo": lo, "hi": None if np.isinf(hi) else hi, "coverage": float(auto.mean()),
            "auto_accuracy": float(correct.sum() / max(auto.sum(), 1)),
            "approve_per_10k": float(1e4 * approve.mean()), "review_per_10k": float(1e4 * review.mean()),
            "decline_per_10k": float(1e4 * decline.mean()),
            "approve_band_accuracy": float(np.mean(y[approve] == 0)) if approve.any() else None,
            "decline_band_precision": float(np.mean(y[decline] == 1)) if decline.any() else None,
            "declines_not_auto_approved": float(np.mean(~approve[y == 1])), "n": n}


def choose_bands(y, p, lo: float, target: float, grid=GRID) -> dict:
    """Decline cut-off hi > lo (or none) that maximises coverage while OOF auto-decided accuracy >= target.

    lo is the model's risk-mode threshold, so every applicant not auto-approved is still declined or reviewed
    and the >= 60% DECLINED catch is preserved. (Without that anchor the problem is degenerate: approving
    everyone has 100% coverage at the approve-all accuracy itself.)
    """
    best = None
    for hi in [t for t in grid if t > lo] + [np.inf]:
        s = band_stats(y, p, lo, hi)
        if s["auto_accuracy"] >= target and (best is None or s["coverage"] > best["coverage"] + 1e-12):
            best = s
    return best


# --------------------------------------------------------------------------- #
# Stage 1: tune (train part only)
# --------------------------------------------------------------------------- #
def stage_tune(n_trials: int, timeout_lgbm: float, timeout_cb: float) -> None:
    """Tune a, b, c on OOF log-loss; OOF probabilities for all candidates; choose every threshold on OOF."""
    check_frozen("tune start")
    X, y = load_train_part()
    say(f"train part: {len(X):,} rows, {int(y.sum()):,} DECLINED ({100 * y.mean():.2f}%)")
    oof = pd.DataFrame({"y": y.values})
    oof["frozen"] = frozen_oof(X, y)
    tuning = {}
    CHECKPOINTS.mkdir(exist_ok=True)
    for kind, timeout in [("a", timeout_lgbm), ("b", timeout_lgbm), ("c", timeout_cb)]:
        ck = CHECKPOINTS / f"{kind}.json"
        if ck.exists():                      # resume: a finished challenger (train part only) is not re-tuned
            r = json.loads(ck.read_text(encoding="utf-8"))
            oof[kind] = np.asarray(r.pop("oof"))
            say(f"  [{kind}] resumed from checkpoint {ck.name} ({r['n_trials']} trials, {r['seconds']}s)")
        else:
            r = tune(kind, X, y, n_trials, timeout)
            oof[kind] = oof_from_cache(kind, r["params"], r.pop("cache"), len(X))
            r["oof_logloss"] = float(log_loss(y, oof[kind]))
            ck.write_text(json.dumps({**r, "oof": oof[kind].tolist()}, default=float), encoding="utf-8")
        tuning[kind] = r
        say(f"  [{kind}] final OOF log-loss {r['oof_logloss']:.5f} | ROC {roc_auc_score(y, oof[kind]):.4f} | "
            f"PR {average_precision_score(y, oof[kind]):.4f}")
    ranked = sorted("abc", key=lambda k: tuning[k]["oof_logloss"])
    oof["d"] = oof[ranked[:2]].mean(axis=1)
    tuning["d"] = {"kind": "d", "members": ranked[:2], "oof_logloss": float(log_loss(y, oof["d"]))}
    say(f"  [d] average of {ranked[:2]}: OOF log-loss {tuning['d']['oof_logloss']:.5f}")
    best = min("abcd", key=lambda k: tuning[k]["oof_logloss"])
    say(f"  best challenger by OOF log-loss (fixed before the pseudo-test is scored): {best}")
    oof.to_csv(OOF_PATH, index=False)
    TUNING_PATH.write_text(json.dumps({"created": date.today().isoformat(), "best_challenger": best,
                                       "ranked_by_oof_logloss": sorted("abcd", key=lambda k: tuning[k]["oof_logloss"]),
                                       "models": tuning}, indent=2, default=float) + "\n", encoding="utf-8")

    yv = y.values
    target = float(1 - yv.mean())                         # OOF approve-all accuracy (>= 94.74%)
    th = {"source": "5-fold stratified OOF predictions on the 80% train part (random_state=42)",
          "acc_target_for_bands": target, "models": {}}
    for k in ["frozen", "a", "b", "c", "d"]:
        p = oof[k].values
        ta = choose_t_acc(yv, p)
        risk_t = FROZEN_T if k == "frozen" else risk_threshold(yv, p)
        bands = choose_bands(yv, p, risk_t, target)
        th["models"][k] = {**ta, "t_risk": risk_t, "oof_recall_at_t_risk": float(np.mean(p[yv == 1] >= risk_t)),
                           "bands": {"lo": bands["lo"], "hi": bands["hi"]}, "oof_bands": bands,
                           "oof_logloss": float(log_loss(yv, p)), "oof_roc_auc": float(roc_auc_score(yv, p)),
                           "oof_pr_auc": float(average_precision_score(yv, p))}
        say(f"  [{k}] t_acc {ta['t_acc']:.4f}: OOF acc {100 * ta['oof_acc']:.3f}% vs approve-all "
            f"{100 * ta['oof_approve_all']:.3f}% ({ta['oof_rows_flagged']} rows flagged) | max OOF p "
            f"{ta['oof_max_p']:.3f}, rows >= 0.5: {ta['oof_rows_ge_05']} | t_risk {risk_t:.4f} | bands "
            f"[{bands['lo']}, {bands['hi']}] coverage {100 * bands['coverage']:.1f}% auto-acc "
            f"{100 * bands['auto_accuracy']:.2f}%")
    THRESH_PATH.write_text(json.dumps(th, indent=2) + "\n", encoding="utf-8")
    say(f"thresholds frozen -> {THRESH_PATH.name} (sha256 {sha256(THRESH_PATH)[:12]})")
    check_frozen("tune end")
    flush_log("tune")


# --------------------------------------------------------------------------- #
# Stage 2: score the pseudo-test once
# --------------------------------------------------------------------------- #
def final_model(kind: str, tuning: dict):
    """Unfitted final estimator for a challenger (d = average of its two members)."""
    if kind == "d":
        return AverageEnsemble([make_pipeline(m, tuning["models"][m]["params"]) for m in tuning["models"]["d"]["members"]])
    return make_pipeline(kind, tuning["models"][kind]["params"])


def stage_score(rescore: bool) -> None:
    """Fit a-d on the whole 80% part and score the pseudo-test once; save the best challenger if it beats the
    frozen model on BOTH pseudo-test ROC-AUC and PR-AUC."""
    check_frozen("score start")
    if TEST_PATH.exists() and not rescore:
        raise SystemExit(f"{TEST_PATH.name} exists: the pseudo-test was already scored. Use --rescore only "
                         "if the earlier run failed.")
    tuning = json.loads(TUNING_PATH.read_text(encoding="utf-8"))
    th_hash = sha256(THRESH_PATH)
    X, y = load_train_part()
    Xte, yte = load_test_part()
    frozen = joblib.load(MODELS / "model_80pct.joblib")
    out = pd.DataFrame({"ID": Xte["ID"].astype(str).values, "y": yte.values})
    out["frozen"] = frozen.predict_proba(Xte)[:, 1]
    saved = pd.read_csv(ROOT / "data" / "predictions_pseudo_test.csv", dtype={"ID": str}).set_index("ID")
    diff = float(np.abs(saved.loc[out.ID, "probability_declined"].values - out["frozen"].values).max())
    say(f"  [frozen] pseudo-test probabilities vs data/predictions_pseudo_test.csv: max |diff| {diff:.1e}")
    with ATTEMPTS_PATH.open("a", encoding="utf-8") as f:     # every attempt is logged, including failed ones
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} score attempt started (thresholds sha256 {th_hash[:12]})\n")
    fitted = {}
    for k in ["a", "b", "c", "d"]:
        t0 = time.perf_counter()
        if k == "d":                      # reuse the fitted members (deterministic refit would be identical)
            members = tuning["models"]["d"]["members"]
            fitted[k] = AverageEnsemble([final_model(m, tuning) for m in members])
            fitted[k].members_, fitted[k].classes_ = [fitted[m] for m in members], np.array([0, 1])
        else:
            fitted[k] = final_model(k, tuning).fit(X, y)
        out[k] = fitted[k].predict_proba(Xte)[:, 1]
        say(f"  [{k}] fitted on {len(X):,} rows in {time.perf_counter() - t0:.0f}s and scored "
            f"{len(Xte):,} pseudo-test rows")
    n_scored = 1
    if RESULTS_PATH.exists():
        n_scored = json.loads(RESULTS_PATH.read_text(encoding="utf-8")).get("pseudo_test_scorings", 0) + 1
    out.to_csv(TEST_PATH, index=False)
    best = tuning["best_challenger"]
    yv = out.y.values
    wins = (roc_auc_score(yv, out[best]) > roc_auc_score(yv, out.frozen)
            and average_precision_score(yv, out[best]) > average_precision_score(yv, out.frozen))
    say(f"  best challenger '{best}': ROC {roc_auc_score(yv, out[best]):.4f} vs frozen "
        f"{roc_auc_score(yv, out.frozen):.4f}; PR {average_precision_score(yv, out[best]):.4f} vs "
        f"{average_precision_score(yv, out.frozen):.4f} -> beats frozen on both: {wins}")
    if wins:
        save_challenger(best, fitted[best], tuning, X, y, out)
    attempts = ATTEMPTS_PATH.read_text(encoding="utf-8").count("score attempt started")
    with ATTEMPTS_PATH.open("a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} score attempt completed (scores written)\n")
    RESULTS_PATH.write_text(json.dumps({"pseudo_test_scorings": n_scored, "scoring_attempts": attempts,
                                        "aborted_attempts": attempts - n_scored, "thresholds_sha256": th_hash,
                                        "challenger_saved": bool(wins), "best_challenger": best},
                                       indent=2) + "\n", encoding="utf-8")
    check_frozen("score end")
    flush_log("score")


def save_challenger(kind: str, model, tuning: dict, X, y, out: pd.DataFrame) -> None:
    """models/challenger/model.joblib + metadata.json (never touches the frozen models)."""
    CHALLENGER_DIR.mkdir(parents=True, exist_ok=True)
    th = json.loads(THRESH_PATH.read_text(encoding="utf-8"))["models"][kind]
    path = CHALLENGER_DIR / "model.joblib"
    joblib.dump(model, path)
    import catboost
    import sklearn
    yv = out.y.values
    meta = {"model_version": "challenger-1.0.0", "created": date.today().isoformat(), "challenger": kind,
            "label": LABELS[kind], "deployed": False,
            "note": "Not used by the website (t = 0.07 frozen model). Selectable in src/predict.py --model challenger.",
            "threshold": th["t_risk"], "t_acc": th["t_acc"], "t_risk": th["t_risk"],
            "thresholds_source": "OOF on the 80% train part",
            "bands": {**th["bands"], "approve_below": th["bands"]["lo"], "decline_at_or_above":
                      th["bands"]["hi"] if th["bands"]["hi"] is not None else 1.01},
            "trained_on": "80% train part only (not refit on 100%); pseudo-test metrics are untouched hold-out scores",
            "gender_used": False, "n_train": int(len(X)), "declined_train": int(y.sum()),
            "training_data": {"n_train": int(len(X)), "declined_train": int(y.sum()),
                              "sha256": sha256(ROOT / "data" / "training_data.csv")},
            "params": tuning["models"].get(kind, {}).get("params"), "members": tuning["models"].get(kind, {}).get("members"),
            "member_params": {m: tuning["models"][m]["params"] for m in tuning["models"].get(kind, {}).get("members", [])},
            "oof": {"logloss": th["oof_logloss"], "roc_auc": th["oof_roc_auc"], "pr_auc": th["oof_pr_auc"]},
            "pseudo_test": {"roc_auc": float(roc_auc_score(yv, out[kind])),
                            "pr_auc": float(average_precision_score(yv, out[kind]))},
            "model_sha256": sha256(path),
            "versions": {"python": sys.version.split()[0], "sklearn": sklearn.__version__,
                         "lightgbm": lightgbm.__version__, "catboost": catboost.__version__}}
    (CHALLENGER_DIR / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    say(f"  saved challenger '{kind}' -> models/challenger/ (sha256 {meta['model_sha256'][:12]})")


# --------------------------------------------------------------------------- #
# Stage 3: report (saved predictions only)
# --------------------------------------------------------------------------- #
def metrics(y: np.ndarray, p: np.ndarray | None, t: float | None, c_fn5: float, c_fn13: float,
            c_fp: float) -> dict:
    """Pseudo-test metrics of 'DECLINED if p >= t' (p None = approve everyone)."""
    pred = np.zeros_like(y) if p is None else (p >= t).astype(int)
    fn = int(((pred == 0) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    n = len(y)
    return {"t": t, "accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
            "roc_auc": None if p is None else roc_auc_score(y, p),
            "pr_auc": None if p is None else average_precision_score(y, p),
            "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
            "f1": f1_score(y, pred, zero_division=0), "mcc": matthews_corrcoef(y, pred),
            "approval_rate": float(1 - pred.mean()), "n_declined_pred": int(pred.sum()),
            "fn": fn, "fp": fp, "cost_5": (fn * c_fn5 + fp * c_fp) / n, "cost_13": (fn * c_fn13 + fp * c_fp) / n,
            "pred": pred}


def bootstrap(y: np.ndarray, preds: dict, B: int = B_BOOT) -> dict:
    """Paired bootstrap (seed 42): 95% CI of accuracy and of accuracy minus approve-all accuracy."""
    names = list(preds)
    C = np.column_stack([preds[k] == y for k in names]).astype(np.float32)
    aa = (y == 0).astype(np.float32)
    rng = np.random.default_rng(RANDOM_STATE)
    acc, diff = [], []
    for _ in range(B // 200):
        idx = rng.integers(0, len(y), size=(200, len(y)))
        a = C[idx].mean(axis=1)
        acc.append(a)
        diff.append(a - aa[idx].mean(axis=1)[:, None])
    acc, diff = np.vstack(acc), np.vstack(diff)
    return {k: {"acc_lo": float(np.percentile(acc[:, j], 2.5)), "acc_hi": float(np.percentile(acc[:, j], 97.5)),
                "diff_lo": float(np.percentile(diff[:, j], 2.5)), "diff_hi": float(np.percentile(diff[:, j], 97.5)),
                "diff_mean": float(diff[:, j].mean())} for j, k in enumerate(names)}


def mcnemar(y: np.ndarray, pred: np.ndarray) -> dict:
    """Exact McNemar test of a classifier vs approve-all (two-sided binomial on the discordant pairs)."""
    right, aa_right = pred == y, y == 0
    b = int((right & ~aa_right).sum())       # model right, approve-all wrong (true declines caught)
    c = int((~right & aa_right).sum())       # model wrong, approve-all right (good applicants declined)
    pv = float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0
    return {"b_model_only_right": b, "c_approve_all_only_right": c, "p_value": pv}


def verdict(acc: float, aa: float, n: int) -> str:
    """'beaten' / 'matched' / 'not reached' comparing correct-row counts."""
    a, b = round(acc * n), round(aa * n)
    return "beaten" if a > b else "matched" if a == b else "not reached"


def plot(oof: pd.DataFrame, th: dict, best: str) -> Path:
    """Figure 26: OOF accuracy and DECLINED recall vs threshold, frozen model vs best challenger."""
    import matplotlib.pyplot as plt
    from eda import BASE, save, set_theme
    set_theme()
    orange = "#E39B3B"
    y = oof.y.values
    xmax = max(0.6, round(max(th["models"][k]["t_acc"] for k in ("frozen", best)) + 0.05, 2))
    grid = GRID[GRID <= xmax]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"wspace": 0.28})
    aa = float(1 - y.mean())
    for k, col, ls in [("frozen", BASE, "-"), (best, orange, "--")]:
        acc, rec = accuracy_curve(y, oof[k].values, grid), recall_curve(y, oof[k].values, grid)
        name = "Frozen model" if k == "frozen" else f"Challenger {k}"
        a1.plot(grid, 100 * acc, color=col, lw=2, ls=ls, label=name)
        a2.plot(grid, 100 * rec, color=col, lw=2, ls=ls, label=name)
        ta = th["models"][k]["t_acc"]
        a1.plot([ta], [100 * th["models"][k]["oof_acc"]], "o", ms=8, color=col, mec="white", mew=2)
        a1.annotate(f"{name}: t_acc {ta:.3f}", (ta, 100 * th["models"][k]["oof_acc"]), xytext=(-150, -28 - 16 * (k != "frozen")),
                    textcoords="offset points", fontsize=8, color="#333333",
                    arrowprops=dict(arrowstyle="-", color="#999999", lw=0.8))
    a1.axhline(100 * aa, color="#555555", lw=1, ls=":")
    a1.text(0.0, 100 * aa + 0.15, f"approve-all {100 * aa:.2f}%", ha="left", va="bottom", fontsize=8, color="#333333")
    a1.axvline(FROZEN_T, color="#999999", lw=0.8)
    a1.set_ylim(75, 96)
    a1.set_xlabel("Threshold t (DECLINED if p >= t)")
    a1.set_ylabel("Accuracy, OOF (%)")
    a1.set_title("Accuracy vs threshold (OOF)", fontsize=10)
    a1.legend(fontsize=8, frameon=False, loc="lower right")
    a2.axhline(100 * RECALL_TARGET, color="#555555", lw=1, ls=":")
    a2.text(xmax, 100 * RECALL_TARGET + 1, "recall target 60%", ha="right", fontsize=8, color="#333333")
    a2.axvline(FROZEN_T, color="#999999", lw=0.8)
    a2.text(FROZEN_T + 0.005, 95, "t = 0.07", fontsize=8, color="#333333", va="top")
    a2.set_ylim(0, 100)
    a2.set_xlabel("Threshold t (DECLINED if p >= t)")
    a2.set_ylabel("DECLINED recall, OOF (%)")
    a2.set_title("DECLINED recall vs threshold (OOF)", fontsize=10)
    a2.legend(fontsize=8, frameon=False, loc="upper right")
    f, c = th["models"]["frozen"], th["models"][best]
    path = save(fig, FIG_NAME,
                f"Out-of-fold (80% train part) curves. Accuracy-optimal thresholds: frozen t_acc {f['t_acc']:.3f} "
                f"(OOF {100 * f['oof_acc']:.2f}%), challenger {best} t_acc {c['t_acc']:.3f} (OOF {100 * c['oof_acc']:.2f}%) "
                f"vs approve-all {100 * aa:.2f}%; recall at those points is {100 * np.mean(oof.frozen.values[y == 1] >= f['t_acc']):.1f}% "
                f"and {100 * np.mean(oof[best].values[y == 1] >= c['t_acc']):.1f}%.")
    plt.close(fig)
    return path


def pct(x, d: int = 2) -> str:
    """Percentage string."""
    return "n/a" if x is None else f"{100 * x:.{d}f}%"


def stage_report() -> None:
    """Every table, McNemar, bands, costs, figure and reports/accuracy_push.md from saved files only."""
    check_frozen("report start")
    meta = json.loads((MODELS / "metadata.json").read_text(encoding="utf-8"))
    ca = meta["cost_assumptions"]
    c_fp, c_fn5 = float(ca["C_FP_inr"]), float(ca["C_FN_inr"])
    c_fn13 = 13 * c_fp
    tuning = json.loads(TUNING_PATH.read_text(encoding="utf-8"))
    th = json.loads(THRESH_PATH.read_text(encoding="utf-8"))
    res = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    assert res["thresholds_sha256"] == sha256(THRESH_PATH), "thresholds changed after the pseudo-test was scored"
    oof = pd.read_csv(OOF_PATH)
    te = pd.read_csv(TEST_PATH, dtype={"ID": str})
    y = te.y.values
    n, aa = len(y), float(np.mean(y == 0))
    best = tuning["best_challenger"]
    M = th["models"]

    # Step 1: frozen model at t_acc and 0.07
    step1 = {"max_p_test": float(te.frozen.max()), "rows_ge_05_test": int((te.frozen >= 0.5).sum()),
             "max_p_oof": M["frozen"]["oof_max_p"], "rows_ge_05_oof": M["frozen"]["oof_rows_ge_05"],
             "t_acc": M["frozen"]["t_acc"]}
    say(f"STEP 1 frozen: t_acc {step1['t_acc']} (OOF acc {100 * M['frozen']['oof_acc']:.3f}% vs approve-all "
        f"{100 * M['frozen']['oof_approve_all']:.3f}%) | max p test {step1['max_p_test']:.4f}, rows >= 0.5: "
        f"{step1['rows_ge_05_test']} | max p OOF {step1['max_p_oof']:.4f}, rows >= 0.5: {step1['rows_ge_05_oof']}")

    rows = [("Approve everyone", "approve_all", None, None)]
    rows += [("Frozen @ 0.07 (risk mode)", "frozen", FROZEN_T, "frozen"),
             (f"Frozen @ t_acc {M['frozen']['t_acc']:.4f}", "frozen", M["frozen"]["t_acc"], "frozen")]
    rows += [(f"{LABELS[k]} @ t_acc {M[k]['t_acc']:.4f}", k, M[k]["t_acc"], k) for k in "abcd"]
    rows += [(f"{LABELS[best]} @ t_risk {M[best]['t_risk']:.4f} (risk mode)", best, M[best]["t_risk"], best)]
    table = []
    for label, key, t, col in rows:
        m = metrics(y, None if col is None else te[col].values, t, c_fn5, c_fn13, c_fp)
        table.append({"label": label, "key": key, **m})
    boot = bootstrap(y, {r["label"]: r["pred"] for r in table})
    for r in table:
        r.update(boot[r["label"]])
        r["verdict"] = verdict(r["accuracy"], aa, n)
        r["mcnemar"] = mcnemar(y, r["pred"])
        say(f"  {r['label']:55s} acc {100 * r['accuracy']:.3f}% [{100 * r['acc_lo']:.2f}, {100 * r['acc_hi']:.2f}] | "
            f"bal {100 * r['balanced_accuracy']:.1f}% | prec {100 * r['precision']:.1f}% rec {100 * r['recall']:.1f}% | "
            f"MCC {r['mcc']:.3f} | declined {r['n_declined_pred']} | McNemar b={r['mcnemar']['b_model_only_right']} "
            f"c={r['mcnemar']['c_approve_all_only_right']} p={r['mcnemar']['p_value']:.4g} | {r['verdict']}")
    best_row = next(r for r in table if r["key"] == best and "t_acc" in r["label"])
    best_acc = max(table[1:], key=lambda r: r["accuracy"])

    # Step 4: three bands (cut-offs from OOF)
    bands = {}
    for k in ["frozen", best]:
        b = M[k]["bands"]
        s = band_stats(y, te[k].values, b["lo"], np.inf if b["hi"] is None else b["hi"])
        bands[k] = {"oof": M[k]["oof_bands"], "test": s}
        say(f"  bands {k}: lo {b['lo']} hi {b['hi']} | test coverage {100 * s['coverage']:.1f}% auto-acc "
            f"{100 * s['auto_accuracy']:.2f}% review/10k {s['review_per_10k']:.0f} decline-band precision "
            f"{pct(s['decline_band_precision'], 1)} | declines not auto-approved {100 * s['declines_not_auto_approved']:.1f}%")

    plot(oof, th, best)
    results = {"created": date.today().isoformat(), "pseudo_test_rows": n, "pseudo_test_declined": int(y.sum()),
               "approve_all_accuracy": aa, "pseudo_test_scorings": res["pseudo_test_scorings"],
               "thresholds_sha256": res["thresholds_sha256"], "challenger_saved": res["challenger_saved"],
               "best_challenger": best, "step1": step1, "aborted_attempts": res.get("aborted_attempts", 0),
               "table": [{k: v for k, v in r.items() if k != "pred"} for r in table], "bands": bands,
               "best_accuracy_row": best_acc["label"],
               "maxp": {k: [float(te[k].max()), int((te[k] >= 0.5).sum())] for k in "abcd"}, "costs": {"c_fp": c_fp, "c_fn_5": c_fn5, "c_fn_13": c_fn13},
               "tuning": {k: {kk: vv for kk, vv in v.items() if kk != "params"} for k, v in tuning["models"].items()}}
    RESULTS_PATH.write_text(json.dumps({**res, **results}, indent=2, default=float) + "\n", encoding="utf-8")
    write_md(results, table, M, bands, best, best_row, best_acc, aa, n)
    check_frozen("report end")
    flush_log("report")


def fmt_p(p: float) -> str:
    """p-value text (exact zero from underflow shown as < 1e-300)."""
    return "< 1e-300" if p == 0 else f"{p:.3g}"


def write_md(r: dict, table: list[dict], M: dict, bands: dict, best: str, best_row: dict, best_acc: dict,
             aa: float, n: int) -> None:
    """reports/accuracy_push.md (about one page), every number from the saved results."""
    s1 = r["step1"]
    f07, fta, risk_row = table[1], table[2], table[-1]
    aa_n = round(aa * n)
    head = ("| Rule (pseudo-test) | Accuracy [95% CI] | Bal. acc | ROC-AUC | PR-AUC | Prec | Recall | F1 | MCC | Approval | "
            "# DECLINED | Cost/app 5:1 | Cost/app 13:1 |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    lines = [head]
    for t in table:
        auc = "n/a" if t["roc_auc"] is None else f"{t['roc_auc']:.4f}"
        ap = "n/a" if t["pr_auc"] is None else f"{t['pr_auc']:.4f}"
        lines.append(f"| {t['label']} | {pct(t['accuracy'], 3)} [{pct(t['acc_lo'])}, {pct(t['acc_hi'])}] | "
                     f"{pct(t['balanced_accuracy'], 1)} | {auc} | {ap} | {pct(t['precision'], 1)} | {pct(t['recall'], 1)} | "
                     f"{t['f1']:.3f} | {t['mcc']:.3f} | {pct(t['approval_rate'], 1)} | {t['n_declined_pred']:,} | "
                     f"{t['cost_5']:,.0f} | {t['cost_13']:,.0f} |")
    band_lines = ["| Model | Cut-offs (OOF) | Coverage | Auto-decided accuracy | Reaches approve-all? | Review per 10,000 | "
                  "Decline-band precision | Declines not auto-approved |", "|---|---|---|---|---|---|---|---|"]
    band_txt = []
    for k, b in bands.items():
        s, o = b["test"], b["oof"]
        hi = "none" if s["hi"] is None else f"{s['hi']:.4f}"
        ok = s["auto_accuracy"] >= aa
        name = "Frozen" if k == "frozen" else f"Challenger {k}"
        band_lines.append(f"| {name} | approve < {s['lo']:.4f}, decline >= {hi} | {pct(s['coverage'], 1)} (OOF "
                          f"{pct(o['coverage'], 1)}) | {pct(s['auto_accuracy'], 3)} (OOF {pct(o['auto_accuracy'], 3)}) | "
                          f"{'yes' if ok else 'no'} | {s['review_per_10k']:,.0f} | {pct(s['decline_band_precision'], 1)} | "
                          f"{pct(s['declines_not_auto_approved'], 1)} |")
        n_auto = s["coverage"] * n
        if ok:
            band_txt.append(f"{name.lower()} {pct(s['auto_accuracy'], 3)} (reached)")
        else:
            band_txt.append(f"{name.lower()} {pct(s['auto_accuracy'], 3)} (not reached, short by "
                            f"{100 * (aa - s['auto_accuracy']):.3f} points, about "
                            f"{round((aa - s['auto_accuracy']) * n_auto)} row(s))")
    tun = ["| Candidate | OOF log-loss | OOF ROC-AUC | OOF PR-AUC | t_acc | OOF acc at t_acc (approve-all) | Optuna trials |",
           "|---|---|---|---|---|---|---|"]
    for k in ["frozen", "a", "b", "c", "d"]:
        nt = r["tuning"].get(k, {}).get("n_trials", "-")
        tun.append(f"| {LABELS[k]} | {M[k]['oof_logloss']:.5f} | {M[k]['oof_roc_auc']:.4f} | {M[k]['oof_pr_auc']:.4f} | "
                   f"{M[k]['t_acc']:.4f} | {pct(M[k]['oof_acc'], 3)} ({pct(M[k]['oof_approve_all'], 3)}) | {nt} |")
    mc = best_row["mcnemar"]
    d_n = round(best_row["accuracy"] * n)
    sig = "statistically significant" if mc["p_value"] < 0.05 else "NOT statistically significant"
    others = "; ".join(f"{t['key']} {pct(t['accuracy'], 3)} ({round(t['accuracy'] * n) - aa_n:+d} rows, McNemar p = "
                       f"{fmt_p(t['mcnemar']['p_value'])})" for t in table[2:7] if t["key"] != best)
    attempts = f"{r['pseudo_test_scorings']} completed scoring"
    if r.get("aborted_attempts"):
        attempts += (f"; {r['aborted_attempts']} earlier attempt crashed before any score was saved or metric computed, "
                     "see `reports/accuracy_push_scoring_attempts.txt`")
    maxp = ", ".join(f"{k} {r['maxp'][k][0]:.3f} / {r['maxp'][k][1]}" for k in "abcd")
    md = f"""# Accuracy push: can we beat approve-all accuracy? ({r['created']})

`src/accuracy_push.py` (tune -> score -> report). Models, thresholds and band cut-offs were all chosen on 5-fold stratified
OOF predictions of the 80% train part (random_state = 42); the thresholds file (sha256 `{r['thresholds_sha256'][:12]}`) was
written before the {n:,}-row pseudo-test was scored ({attempts}). Gender is not a feature. Frozen files were hash-checked
at the start and end of every stage.

**Answer.** Approve-all: {pct(aa, 3)} ({aa_n:,} correct). Pre-registered challenger {best} ({LABELS[best]}, lowest OOF
log-loss) at its OOF threshold t_acc = {best_row['t']:.4f}: **{pct(best_row['accuracy'], 3)} ({d_n:,} correct), so 94.74% is
{best_row['verdict'].upper()} by {d_n - aa_n} row(s)**, but the gain is {sig}: McNemar exact p = {fmt_p(mc['p_value'])}
({mc['b_model_only_right']} declines caught vs {mc['c_approve_all_only_right']} good applicant(s) declined), paired-bootstrap
difference {100 * best_row['diff_mean']:+.3f} points [95% CI {100 * best_row['diff_lo']:+.3f}, {100 * best_row['diff_hi']:+.3f}].
It declines {best_row['n_declined_pred']} of {n:,} applicants (recall {pct(best_row['recall'], 1)}). For context only (not
pre-registered; picking the best of these after seeing the test would be test-set selection): {others}.

**Why so small (step 1).** Accuracy-optimal rules decline only when P(decline) > 0.5. Frozen model: max pseudo-test
probability {s1['max_p_test']:.3f}, {s1['rows_ge_05_test']} rows >= 0.5 (OOF max {s1['max_p_oof']:.3f}, {s1['rows_ge_05_oof']}
row); its OOF t_acc = {s1['t_acc']:.4f} declines {fta['n_declined_pred']} pseudo-test rows, i.e. it *is* approve-all.
Challengers (max p / rows >= 0.5): {maxp}.

## Candidates (OOF, 80% train part)
{chr(10).join(tun)}

## Pseudo-test comparison (cost in INR per application: C_FP {r['costs']['c_fp']:,.0f}; C_FN {r['costs']['c_fn_5']:,.0f} at 5:1, {r['costs']['c_fn_13']:,.0f} at 13:1)
{chr(10).join(lines)}

## Three-band auto-decision (cut-offs from OOF; approve cut-off = risk-mode threshold, so >= 60% of declines are never auto-approved)
{chr(10).join(band_lines)}

Both band rules reach the approve-all accuracy on OOF; on the pseudo-test: {'; '.join(band_txt)}. Without the
approve-cut-off anchor the optimum is the trivial "approve everyone" (100% coverage at exactly approve-all accuracy).

Figure: `reports/figures/{FIG_NAME}.png` (OOF accuracy and DECLINED recall vs threshold).

## Two operating points
* **Accuracy mode** (benchmark answer only): challenger {best} at t_acc = {best_row['t']:.4f}: accuracy {pct(best_row['accuracy'], 3)},
  recall {pct(best_row['recall'], 1)}, MCC {best_row['mcc']:.3f}. Produce it with `python src/predict.py --input <csv> --output <csv>
  --model challenger --mode accuracy` (pseudo-test file: `reports/predictions_pseudo_test_accuracy_mode.csv`). The frozen model has
  no real accuracy mode: its t_acc declines nobody.
* **Risk mode** (deployed): frozen model at t = 0.07: accuracy {pct(f07['accuracy'])}, balanced accuracy
  {pct(f07['balanced_accuracy'], 1)}, recall {pct(f07['recall'], 1)}, MCC {f07['mcc']:.3f}. Challenger {best} in risk mode
  (OOF t = {risk_row['t']:.4f}): recall {pct(risk_row['recall'], 1)}, precision {pct(risk_row['precision'], 1)}, accuracy {pct(risk_row['accuracy'])}.

## Recommendation
{recommendation(r, table, best, best_row, f07, risk_row, aa)}
"""
    MD_PATH.write_text(md, encoding="utf-8")
    say(f"wrote {MD_PATH.name}")


def recommendation(r, table, best, best_row, f07, risk_row, aa) -> str:
    """Recommendation text derived from the measured numbers."""
    n = int(r["pseudo_test_rows"])
    aa_row = table[0]
    c5 = min(table, key=lambda t: t["cost_5"])
    c13 = min(table, key=lambda t: t["cost_13"])
    gain_rows = round(best_row["accuracy"] * n) - round(aa * n)
    out = [f"**Submit risk mode: the frozen model at t = 0.07** (website unchanged). It is the only rule here that meets the "
           f"recall >= 60% policy on the pseudo-test ({pct(f07['recall'], 1)}), and it beats approve-all on every metric that "
           f"does not reward the majority class: balanced accuracy {pct(f07['balanced_accuracy'], 1)} vs 50.0%, MCC "
           f"{f07['mcc']:.3f} vs 0, PR-AUC {f07['pr_auc']:.3f} vs prevalence {1 - aa:.3f}. Quote accuracy mode only as the answer "
           f"to the accuracy benchmark: 94.74% is {best_row['verdict']} by {gain_rows} row(s), within noise, at the price of "
           f"recall {pct(f07['recall'], 1)} -> {pct(best_row['recall'], 1)}."]
    out.append(f"Cost (threshold.md): at 5:1 risk mode costs INR {f07['cost_5']:,.0f}/app vs approve-all {aa_row['cost_5']:,.0f} "
               f"and accuracy mode {best_row['cost_5']:,.0f} (cheapest row: {c5['label']}); as threshold.md already states, "
               f"t = 0.07 only pays above about 6.5:1. At 13:1 risk mode costs {f07['cost_13']:,.0f} vs approve-all "
               f"{aa_row['cost_13']:,.0f} and accuracy mode {best_row['cost_13']:,.0f} (cheapest row: {c13['label']}, "
               f"{c13['cost_13']:,.0f}).")
    if r["challenger_saved"]:
        out.append(f"Challenger {best} beat the frozen model on both pseudo-test ROC-AUC ({best_row['roc_auc']:.4f} vs "
                   f"{f07['roc_auc']:.4f}) and PR-AUC ({best_row['pr_auc']:.4f} vs {f07['pr_auc']:.4f}), so it is saved in "
                   "`models/challenger/` and selectable with `python src/predict.py --model challenger`. It is not switched in: "
                   f"its risk-mode threshold (chosen on OOF) gives recall {pct(risk_row['recall'], 1)} on the pseudo-test, "
                   f"{'below' if risk_row['recall'] < RECALL_TARGET else 'above'} the 60% target, and the website keeps "
                   "t = 0.07 unless you approve a change.")
    else:
        out.append(f"Challenger {best} did not beat the frozen model on both pseudo-test ROC-AUC and PR-AUC, so nothing was "
                   "saved to `models/challenger/` and `src/predict.py` is unchanged.")
    return "\n\n".join(out)


def main(argv=None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["tune", "score", "report", "all"])
    ap.add_argument("--trials", type=int, default=60, help="Optuna trials per challenger (<= 60)")
    ap.add_argument("--timeout-lgbm", type=float, default=2400, help="Optuna time budget per LightGBM challenger (s)")
    ap.add_argument("--timeout-cb", type=float, default=3600, help="Optuna time budget for CatBoost (s)")
    ap.add_argument("--rescore", action="store_true", help="allow scoring the pseudo-test again (recorded)")
    a = ap.parse_args(argv)
    if a.trials > 60:
        raise SystemExit("at most 60 trials per challenger")
    if a.stage in ("tune", "all"):
        stage_tune(a.trials, a.timeout_lgbm, a.timeout_cb)
    if a.stage in ("score", "all"):
        stage_score(a.rescore)
    if a.stage in ("report", "all"):
        stage_report()


if __name__ == "__main__":
    import accuracy_push       # run through the importable module so pickled classes are accuracy_push.*
    accuracy_push.main()
