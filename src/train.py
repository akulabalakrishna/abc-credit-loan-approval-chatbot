"""Fit the frozen LightGBM recipe in a new output directory."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import joblib
import lightgbm
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import sklearn
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from clean import DATA_PATH, RANDOM_STATE, REPORTS, ROOT, DataCleaner, prepare_training_data, read_raw_csv
from eda import BASE, DECLINE, GREY, markdown_table, save, set_theme
from features import CAT_COLS, LGBM_PARAMS, FeatureBuilder, features_for
from split import SPLIT_PATH, load_split, train_part

MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "model.joblib"
META_PATH = MODELS_DIR / "metadata.json"
BEST_PARAMS_PATH = REPORTS / "best_params.json"
MODEL_VERSION = "1.0.0"

CHOSEN_QUESTIONS = ("age", "vehicle", "down_payment", "pincode", "past_loans")   # reports/questions.md (Day 4)
PIN_ENCODING = "pin3_cat"                                                        # reports/pincode_encoding.csv
FEATURES = features_for(CHOSEN_QUESTIONS, PIN_ENCODING)
CAT_FEATURES = [c for c in FEATURES if c in CAT_COLS]
NUM_FEATURES = [c for c in FEATURES if c not in CAT_COLS]
# Raw fields the chatbot passes to the model (Loan_Amount and LTV are computed from price and down payment).
REQUIRED_INPUTS = ["Age", "Model_Description", "Loan_Amount", "LTV", "Pincode", "PAST_LOANS_ACTIVE"]

FOLDS = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
DETERMINISTIC = dict(deterministic=True, force_col_wise=True)
LOG: list[str] = []


def say(*parts) -> None:
    """Print and keep the line for reports/day05_run_output.txt."""
    line = " ".join(str(p) for p in parts)
    print(line, flush=True)
    LOG.append(line)


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
def _cats_to_str(X: pd.DataFrame) -> pd.DataFrame:
    """CatBoost needs string categories without NaN."""
    X = X.copy()
    for c in CAT_FEATURES:
        X[c] = X[c].astype(object).where(X[c].notna(), "NA").astype(str)
    return X


def make_encoder(kind: str):
    """Encoder after FeatureBuilder: 'onehot' (LogReg), 'ordinal' (RF), 'native', 'catboost'."""
    if kind == "onehot":
        return ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30, sparse_output=False),
             CAT_FEATURES),
            ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                              ("sc", StandardScaler())]), NUM_FEATURES)])
    if kind == "ordinal":
        return ColumnTransformer([
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-2, encoded_missing_value=-1),
             CAT_FEATURES),
            ("num", "passthrough", NUM_FEATURES)], verbose_feature_names_out=False).set_output(transform="pandas")
    if kind == "native":
        return "passthrough"
    if kind == "catboost":
        return FunctionTransformer(_cats_to_str)
    raise ValueError(kind)


def make_estimator(model: str, imbalance: str = "weights", params: dict | None = None):
    """Estimator for a model family; ``imbalance`` = 'none' | 'weights'."""
    weighted = imbalance == "weights"
    if model == "dummy":
        return DummyClassifier(strategy="prior")
    if model == "logreg":
        return LogisticRegression(C=(params or {}).get("C", 1.0), max_iter=3000,
                                  class_weight="balanced" if weighted else None)
    if model == "rf":
        return RandomForestClassifier(n_estimators=500, min_samples_leaf=20, max_features="sqrt", n_jobs=-1,
                                      class_weight="balanced_subsample" if weighted else None,
                                      random_state=RANDOM_STATE)
    if model == "lgbm":
        p = {**LGBM_PARAMS, **DETERMINISTIC, **(params or {})}
        if weighted and "scale_pos_weight" not in p:
            p["class_weight"] = "balanced"            # weight ratio = neg/pos of each training fold
        return LGBMClassifier(**p)
    if model == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=600, learning_rate=0.08, depth=6, cat_features=CAT_FEATURES,
                                  auto_class_weights="Balanced" if weighted else None, random_seed=RANDOM_STATE,
                                  verbose=0, allow_writing_files=False, thread_count=-1)
    raise ValueError(model)


ENCODER_FOR = {"dummy": "native", "logreg": "onehot", "rf": "ordinal", "lgbm": "native", "catboost": "catboost"}


def build_pipeline(model: str = "lgbm", imbalance: str = "weights", params: dict | None = None,
                   questions=CHOSEN_QUESTIONS, pincode_encoding: str = PIN_ENCODING):
    """Build a pipeline that fits preprocessing and the estimator on the supplied rows."""
    if imbalance not in {"none", "weights"}:
        raise ValueError(f"Unknown class imbalance setting: {imbalance}")
    steps = [("clean", DataCleaner()), ("features", FeatureBuilder(tuple(questions), pincode_encoding))]
    steps += [("encode", make_encoder(ENCODER_FOR[model])), ("model", make_estimator(model, imbalance, params))]
    return ImbPipeline(steps)


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def latency_per_row(pipe, X: pd.DataFrame, n: int = 500, warmup: int = 20, batch: int = 1000) -> dict:
    """End-to-end single-row latency (raw row -> probability) in ms, as the chatbot calls the model.

    The same ``n`` rows (seed 42) for every model, ``warmup`` untimed calls first; rows are pre-sliced so
    only predict_proba is timed. Also reports per-row time inside a batch of ``batch`` rows.
    """
    rows = X.sample(n=min(n, len(X)), random_state=RANDOM_STATE)
    singles = [rows.iloc[[i]] for i in range(len(rows))]
    for r in singles[:warmup]:
        pipe.predict_proba(r)
    times = []
    for r in singles:
        t0 = time.perf_counter()
        pipe.predict_proba(r)
        times.append(1000 * (time.perf_counter() - t0))
    t = np.asarray(times)
    # Model-only latency: the same rows pre-transformed by the fitted preprocessing, one row per call.
    Z = pipe[:-1].transform(rows)
    model = pipe[-1]
    zrows = [Z.iloc[[i]] if hasattr(Z, "iloc") else Z[i:i + 1] for i in range(len(rows))]
    for z in zrows[:warmup]:
        model.predict_proba(z)
    mt = []
    for z in zrows:
        t0 = time.perf_counter()
        model.predict_proba(z)
        mt.append(1000 * (time.perf_counter() - t0))
    big = X.sample(n=min(batch, len(X)), random_state=RANDOM_STATE)
    t0 = time.perf_counter()
    pipe.predict_proba(big)
    per_row_batch = 1000 * (time.perf_counter() - t0) / len(big)
    return {"ms_mean": float(t.mean()), "ms_sd": float(t.std(ddof=1)), "ms_p95": float(np.percentile(t, 95)),
            "model_ms_mean": float(np.mean(mt)), "model_ms_p95": float(np.percentile(mt, 95)),
            "ms_batch_per_row": float(per_row_batch)}


def cv_report(make_pipe, X: pd.DataFrame, y: pd.Series, latency: bool = True) -> dict:
    """5-fold CV of a pipeline factory: metrics per fold (held-out and train), fit time, latency on fold 1."""
    rec = {k: [] for k in ["roc_auc", "pr_auc", "brier", "recall_05", "precision_05", "train_roc_auc", "fit_s"]}
    lat = None
    for i, (tr, te) in enumerate(FOLDS.split(X, y)):
        pipe = make_pipe()
        t0 = time.perf_counter()
        pipe.fit(X.iloc[tr], y.iloc[tr])
        rec["fit_s"].append(time.perf_counter() - t0)
        p = pipe.predict_proba(X.iloc[te])[:, 1]
        yt = y.iloc[te]
        rec["roc_auc"].append(roc_auc_score(yt, p))
        rec["pr_auc"].append(average_precision_score(yt, p))
        rec["brier"].append(brier_score_loss(yt, p))
        rec["recall_05"].append(recall_score(yt, p >= 0.5, zero_division=0))
        rec["precision_05"].append(precision_score(yt, p >= 0.5, zero_division=0))
        rec["train_roc_auc"].append(roc_auc_score(y.iloc[tr], pipe.predict_proba(X.iloc[tr])[:, 1]))
        if latency and i == 0:
            lat = latency_per_row(pipe, X.iloc[te])
    out = {}
    for k, v in rec.items():
        out[f"{k}_mean"], out[f"{k}_sd"] = float(np.mean(v)), float(np.std(v, ddof=1))
    out["fold_roc_auc"] = [round(v, 4) for v in rec["roc_auc"]]
    out["fold_pr_auc"] = [round(v, 4) for v in rec["pr_auc"]]
    out["fold_train_roc_auc"] = [round(v, 4) for v in rec["train_roc_auc"]]
    out["gap_mean"] = out["train_roc_auc_mean"] - out["roc_auc_mean"]
    if lat:
        out.update(lat)
    return out


def _fmt(r: dict, k: str, d: int = 4) -> str:
    """'mean ± sd' for a metric in a cv_report row."""
    return f"{r[f'{k}_mean']:.{d}f} ± {r[f'{k}_sd']:.{d}f}"


def compare_models(X, y, include_catboost: bool = True) -> pd.DataFrame:
    """Dummy, LogReg, RF, LightGBM (+ CatBoost), each with its balanced weighting, plus LightGBM on 9 questions."""
    specs = [("Dummy (prior)", "dummy", "weights", CHOSEN_QUESTIONS),
             ("Logistic Regression (balanced)", "logreg", "weights", CHOSEN_QUESTIONS),
             ("Random Forest (balanced_subsample)", "rf", "weights", CHOSEN_QUESTIONS),
             ("LightGBM (class weights)", "lgbm", "weights", CHOSEN_QUESTIONS)]
    if include_catboost:
        specs.append(("CatBoost (Balanced)", "catboost", "weights", CHOSEN_QUESTIONS))
    from features import CANDIDATES
    specs.append(("LightGBM, all 9 questions (reference)", "lgbm", "weights", tuple(CANDIDATES)))
    rows = []
    for name, model, imb, qs in specs:
        r = cv_report(lambda: build_pipeline(model, imb, questions=qs), X, y)
        rows.append({"model": name, "key": model, "questions": len(qs), **r})
        say(f"  {name:40s} ROC {_fmt(r, 'roc_auc')} | PR {_fmt(r, 'pr_auc')} | Brier {r['brier_mean']:.4f} | "
            f"rec@0.5 {r['recall_05_mean']:.3f} | fit {r['fit_s_mean']:.1f}s | "
            f"latency {r['ms_mean']:.1f}±{r['ms_sd']:.1f} ms (p95 {r['ms_p95']:.1f}; model-only p95 "
            f"{r['model_ms_p95']:.2f})")
    return pd.DataFrame(rows)


def choose(df: pd.DataFrame, label: str, order: list[str]) -> str:
    """Best mean PR-AUC; a simpler option (earlier in ``order``) wins if within 1 fold-SD of the best."""
    best = df.loc[df.pr_auc_mean.idxmax()]
    close = df[(df.pr_auc_mean >= best.pr_auc_mean - best.pr_auc_sd) & df.key.isin(order)]
    pick = min(close.key, key=order.index)
    say(f"  -> {label}: best PR-AUC is '{best.key}' ({best.pr_auc_mean:.4f} ± {best.pr_auc_sd:.4f}); "
        f"within 1 SD and simplest: '{pick}'")
    return pick


# --------------------------------------------------------------------------- #
# Optuna tuning (preprocessing cached per fold; early stopping on an inner split)
# --------------------------------------------------------------------------- #
def fold_cache(X, y) -> list[dict]:
    """Per outer fold: clean+features fitted on the fold's training rows; inner 85/15 split for early stopping."""
    cache = []
    for tr, te in FOLDS.split(X, y):
        pre = Pipeline([("clean", DataCleaner()), ("features", FeatureBuilder(CHOSEN_QUESTIONS, PIN_ENCODING))])
        Ztr = pre.fit_transform(X.iloc[tr])
        Zte = pre.transform(X.iloc[te])
        ytr, yte = y.iloc[tr], y.iloc[te]
        i_fit, i_es = train_test_split(np.arange(len(Ztr)), test_size=0.15, stratify=ytr, random_state=RANDOM_STATE)
        cache.append({"Zfit": Ztr.iloc[i_fit], "yfit": ytr.iloc[i_fit], "Zes": Ztr.iloc[i_es], "yes": ytr.iloc[i_es],
                      "Ztr": Ztr, "ytr": ytr, "Zte": Zte, "yte": yte})
    return cache


def suggest(trial: optuna.Trial, imbalance: str) -> dict:
    """The LightGBM search space (see plans/day05_plan.md)."""
    p = {"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
         "num_leaves": trial.suggest_int("num_leaves", 8, 128, log=True),
         "min_child_samples": trial.suggest_int("min_child_samples", 20, 600, log=True),
         "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
         "subsample": trial.suggest_float("subsample", 0.5, 1.0),
         "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
         "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
         "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 0.5),
         "cat_smooth": trial.suggest_float("cat_smooth", 1, 100, log=True),
         "min_data_per_group": trial.suggest_int("min_data_per_group", 20, 300, log=True)}
    if imbalance == "weights":
        p["scale_pos_weight"] = trial.suggest_float("scale_pos_weight", 1, 25, log=True)
    return p


def fit_early_stopped(params: dict, c: dict) -> LGBMClassifier:
    """LightGBM with up to 3000 trees, early stopping (100 rounds, PR-AUC) on the inner 15% split of a fold."""
    m = LGBMClassifier(**{**LGBM_PARAMS, **DETERMINISTIC, **params, "n_estimators": 3000,
                          "metric": "average_precision", "subsample_freq": 1})
    m.fit(c["Zfit"], c["yfit"], eval_X=c["Zes"], eval_y=c["yes"],
          callbacks=[lightgbm.early_stopping(100, first_metric_only=True, verbose=False)])
    return m


def tune(X, y, imbalance: str, n_trials: int) -> optuna.Study:
    """Maximise mean 5-fold CV PR-AUC; TPE (seed 42) + median pruner reporting after each fold."""
    cache = fold_cache(X, y)

    def objective(trial: optuna.Trial) -> float:
        params = suggest(trial, imbalance)
        prs, rocs, iters = [], [], []
        for i, c in enumerate(cache):
            m = fit_early_stopped(params, c)
            p = m.predict_proba(c["Zte"])[:, 1]
            prs.append(average_precision_score(c["yte"], p))
            rocs.append(roc_auc_score(c["yte"], p))
            iters.append(m.best_iteration_)
            trial.report(float(np.mean(prs)), i)
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("roc_auc", float(np.mean(rocs)))
        trial.set_user_attr("pr_auc_sd", float(np.std(prs, ddof=1)))
        trial.set_user_attr("best_iters", [int(v) for v in iters])
        return float(np.mean(prs))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1))
    t0 = time.perf_counter()

    def progress(st, tr):
        if tr.number % 10 == 9 or tr.number == 0:
            say(f"  trial {tr.number + 1:3d}: best PR-AUC {st.best_value:.4f} | {time.perf_counter() - t0:.0f}s")

    study.optimize(objective, n_trials=n_trials, callbacks=[progress])
    return study


def plot_optuna(study: optuna.Study) -> None:
    """Figure 17: PR-AUC per trial with the running best, and parameter importances."""
    df = study.trials_dataframe()
    done = df[df.state == "COMPLETE"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"wspace": 0.45})
    a1.scatter(done.number + 1, done.value, s=14, color=GREY, label="completed trial")
    a1.plot(done.number + 1, done.value.cummax(), color=DECLINE, lw=1.8, label="best so far")
    a1.set_xlabel("Trial")
    a1.set_ylabel("CV PR-AUC (mean of 5 folds)")
    a1.set_title("Optuna search (TPE, median pruning)", fontsize=10)
    a1.legend(fontsize=8, frameon=False, loc="lower right")
    imp = pd.Series(optuna.importance.get_param_importances(study)).sort_values()
    a2.barh(imp.index, imp.values, color=BASE)
    a2.set_xlabel("Importance for PR-AUC (fANOVA)")
    a2.set_title("Which hyper-parameters mattered", fontsize=10)
    n_pruned = int((df.state == "PRUNED").sum())
    save(fig, "17_optuna_history",
         f"{len(df)} trials ({n_pruned} pruned early); best CV PR-AUC {study.best_value:.4f}. "
         f"The most influential parameter was {imp.index[-1]} ({imp.values[-1]:.2f} of explained variance).")
    plt.close(fig)


def plot_train_vs_cv(untuned: dict, tuned: dict) -> None:
    """Figure 18: train vs held-out ROC-AUC per fold, untuned vs tuned LightGBM."""
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(5)
    w = 0.2
    for j, (lab, r, col) in enumerate([("untuned", untuned, GREY), ("tuned", tuned, BASE)]):
        ax.bar(x + (2 * j - 1.5) * w, r["fold_train_roc_auc"], w, color=col, alpha=0.5, label=f"{lab}: train")
        ax.bar(x + (2 * j - 0.5) * w, r["fold_roc_auc"], w, color=col, label=f"{lab}: held-out fold")
    ax.set_xticks(x, [f"fold {i + 1}" for i in x])
    lo = min(min(untuned["fold_roc_auc"]), min(tuned["fold_roc_auc"])) - 0.02
    hi = max(max(untuned["fold_train_roc_auc"]), max(tuned["fold_train_roc_auc"])) + 0.02
    ax.set_ylim(lo, hi)
    ax.set_ylabel("ROC-AUC")
    ax.set_xlabel("")
    ax.set_title("Train vs held-out ROC-AUC per fold", pad=26)
    ax.legend(fontsize=8, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "18_train_vs_cv",
         f"Train-minus-CV ROC-AUC gap: untuned {untuned['gap_mean']:.4f}, tuned {tuned['gap_mean']:.4f}; held-out "
         f"AUC {untuned['roc_auc_mean']:.4f} -> {tuned['roc_auc_mean']:.4f}. A smaller gap with a higher held-out score "
         "means tuning reduced over-fitting rather than adding it.")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Final selection: tuned LightGBM vs fairly-configured challengers, paired by fold
# --------------------------------------------------------------------------- #
SIMPLICITY = ["logreg", "lgbm", "rf", "catboost"]


def final_selection(X, y, best: dict) -> dict:
    """Compare tuned LightGBM with a LogReg C-grid (with/without weights) and CatBoost without weights.

    All candidates share the same 5 folds, so they are compared on PAIRED fold differences in PR-AUC: a
    candidate counts as 'as good as the best' if the best's mean advantage is within one standard error of
    the paired difference (SD(diff)/sqrt(5)). The simplest as-good candidate wins.
    """
    cands = [("LightGBM tuned", "lgbm", best["imbalance"], final_params(best)),
             ("CatBoost, no weights", "catboost", "none", None)]
    cands += [(f"LogReg C={c} ({imb})", "logreg", imb, {"C": c}) for c in [0.03, 0.3, 1.0, 3.0]
              for imb in ["none", "weights"]]
    rows = []
    for name, model, imb, params in cands:
        r = cv_report(lambda: build_pipeline(model, imb, params), X, y, latency=False)
        rows.append({"name": name, "model": model, "imbalance": imb, "params": params, **r})
        say(f"  {name:28s} ROC {_fmt(r, 'roc_auc')} | PR {_fmt(r, 'pr_auc')} | Brier {r['brier_mean']:.4f}")
    df = pd.DataFrame(rows)
    top = df.loc[df.pr_auc_mean.idxmax()]
    diffs = np.array([np.subtract(top.fold_pr_auc, f) for f in df.fold_pr_auc])
    df["paired_diff_mean"] = diffs.mean(axis=1)
    df["paired_diff_se"] = diffs.std(axis=1, ddof=1) / np.sqrt(diffs.shape[1])
    df["as_good"] = df.paired_diff_mean <= df.paired_diff_se
    ok = df[df.as_good].assign(rank=lambda d: d.model.map(SIMPLICITY.index))
    pick = ok.sort_values(["rank", "pr_auc_mean"], ascending=[True, False]).iloc[0]
    say(f"  -> best PR-AUC: {top['name']} ({top.pr_auc_mean:.4f}); as good (paired, within 1 SE): "
        f"{ok['name'].tolist()}; simplest: {pick['name']}")
    return {"table": df.drop(columns=["fold_train_roc_auc"]).to_dict("records"), "best": top["name"],
            "pick": {"name": pick["name"], "model": pick["model"], "imbalance": pick["imbalance"],
                     "params": pick["params"]}}


# --------------------------------------------------------------------------- #
# Final model
# --------------------------------------------------------------------------- #
def sha256(path) -> str:
    """SHA-256 of a file (data versioning without git)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def final_params(best: dict) -> dict:
    """Best Optuna params + n_estimators = median early-stopped iterations, scaled for the 15% inner holdout."""
    p = dict(best["params"])
    p["n_estimators"] = int(round(np.median(best["best_iters"]) / 0.85))
    p["subsample_freq"] = 1
    return p


def load_train() -> tuple[pd.DataFrame, pd.Series]:
    """The 80% train part (asserts no pseudo-test ID), index reset."""
    X, y, _ = prepare_training_data(read_raw_csv())
    X, y = train_part(X, y)
    return X.reset_index(drop=True), y.reset_index(drop=True)


def reproduce(output_dir: Path, *, full_data: bool) -> None:
    """Fit the frozen recipe without writing to the release models or reports."""
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    if sha256(DATA_PATH) != meta["training_data"]["sha256"]:
        raise ValueError("Supplied training CSV differs from the frozen data")
    best = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8"))
    if best["imbalance"] != "none":
        raise ValueError("Frozen recipe requires the no-resampling setting")
    output_dir = output_dir.resolve()
    protected = {ROOT / name for name in ("models", "reports", "data", "submission")}
    if output_dir == ROOT or any(output_dir.is_relative_to(path) for path in protected):
        raise ValueError("Choose a new output directory outside the release artifact folders")
    output_dir.mkdir(parents=True, exist_ok=False)
    X, y, _ = prepare_training_data(read_raw_csv())
    if not full_data:
        X, y = train_part(X, y)
    X, y = X.reset_index(drop=True), y.reset_index(drop=True)
    model = build_pipeline("lgbm", "none", final_params(best)).fit(X, y)
    name = "model.joblib" if full_data else "model_80pct.joblib"
    joblib.dump(model, output_dir / name)
    recipe = {
        "model": name,
        "threshold": meta["threshold"],
        "training_rows": len(X),
        "declined_rows": int(y.sum()),
        "dataset_sha256": meta["training_data"]["sha256"],
        "params": final_params(best),
        "split": "all labelled rows" if full_data else "saved 80% train partition",
    }
    (output_dir / "reproduction.json").write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
    print(f"Fit {name} on {len(X):,} supplied rows. Output: {output_dir}")


def main(argv=None, *, full_data=False) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path, help="New directory for the scratch fit")
    args = parser.parse_args(argv)
    reproduce(args.output_dir, full_data=full_data)


if __name__ == "__main__":
    main()
