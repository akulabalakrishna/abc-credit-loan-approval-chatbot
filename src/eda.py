"""Day 3 EDA helpers: decline-rate tables with confidence intervals, field ranking
(single-feature CV AUC, mutual information, Information Value), association
measures and a single plotting theme.

The notebook ``notebooks/01_eda.ipynb`` only calls these functions and narrates.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from clean import (CATEGORICAL_COLS, NUMERIC_COLS, PINCODE_COL, RANDOM_STATE, ROOT, DataCleaner,
                   prepare_training_data, read_raw_csv)

FIG_DIR = ROOT / "reports" / "figures"
FIELDS = NUMERIC_COLS + CATEGORICAL_COLS + [PINCODE_COL]
UNITS = {"Age": "years", "Loan_Amount": "INR", "LTV": "%", "Net_salary": "INR / month"}
SMALL_N = 30

# One theme for every chart.
BASE, DECLINE, GREY = "#3B6EA8", "#C0392B", "#B8B8B8"
PALETTE = [BASE, "#E39B3B", "#4E9F6E", "#8E6BB0", "#7F7F7F", "#C0392B"]


def set_theme() -> None:
    """Apply the project chart theme."""
    sns.set_theme(style="whitegrid", palette=PALETTE, font_scale=0.95)
    plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 150, "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False})


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_clean() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Return (clean frame with y and raw_* numerics, coerced uncleaned X, y).

    The clean frame is what EDA conclusions are drawn from; raw_* columns keep the
    uncapped values (zeros and outliers) for the distribution plots only.
    """
    X, y, _ = prepare_training_data(read_raw_csv())
    df = DataCleaner().fit(X).transform(X)
    df["y"] = y
    for c in NUMERIC_COLS:
        df[f"raw_{c}"] = X[c]
    return df, X, y


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def wilson_ci(k, n, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    """Wilson score 95% interval for a proportion k/n (valid near 0%). Returns (low, high) in %."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = np.divide(k, n, out=np.zeros_like(k), where=n > 0)
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return 100 * np.clip(centre - half, 0, 1), 100 * np.clip(centre + half, 0, 1)


def decline_table(df: pd.DataFrame, col: str, bins: int | None = None, target: str = "y") -> pd.DataFrame:
    """Decline rate per category (or per equal-frequency bin) with n, 95% CI and a small-n flag."""
    key = pd.qcut(df[col], bins, duplicates="drop") if bins else df[col]
    g = df.groupby(key, observed=True)[target].agg(n="size", declines="sum")
    g["rate"] = 100 * g.declines / g.n
    g["ci_low"], g["ci_high"] = wilson_ci(g.declines, g.n)
    g["small_n"] = g.n < SMALL_N
    g.index = g.index.astype(str)
    return g


def iv_woe(df: pd.DataFrame, col: str, bins: int = 10, target: str = "y") -> tuple[pd.DataFrame, float]:
    """Weight of Evidence table and Information Value; numerics in equal-frequency deciles, +0.5 smoothing."""
    s = df[col]
    if pd.api.types.is_numeric_dtype(s) and s.nunique() > bins:
        s = pd.qcut(s.rank(method="first"), bins, labels=False)
    t = df.groupby(s, observed=True)[target].agg(n="size", bad="sum")
    t["good"] = t.n - t.bad
    dist_good = (t.good + 0.5) / (t.good.sum() + 0.5 * len(t))
    dist_bad = (t.bad + 0.5) / (t.bad.sum() + 0.5 * len(t))
    t["woe"] = np.log(dist_good / dist_bad)
    t["iv_part"] = (dist_good - dist_bad) * t.woe
    return t, float(t.iv_part.sum())


def iv_strength(iv: float) -> str:
    """Conventional reading of an Information Value."""
    return ("useless" if iv < 0.02 else "weak" if iv < 0.1 else "medium" if iv < 0.3
            else "strong" if iv < 0.5 else "very strong (>0.5: check leakage/cardinality)")


def single_feature_auc(X: pd.DataFrame, y: pd.Series, col: str) -> float:
    """5-fold CV ROC-AUC of HistGB on one raw field, cleaned inside each fold (no leakage)."""
    if col in NUMERIC_COLS:
        step, is_cat = ("passthrough", [False])
    else:
        step = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
        is_cat = [col != PINCODE_COL]          # pincode: ordinal-as-numeric (14k levels)
    model = Pipeline([
        ("clean", DataCleaner()),
        ("pick", ColumnTransformer([("f", step, [col])])),
        ("gb", HistGradientBoostingClassifier(categorical_features=is_cat, random_state=RANDOM_STATE)),
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    return float(cross_val_score(model, X, y, cv=cv, scoring="roc_auc").mean())


def rank_fields(df: pd.DataFrame, X: pd.DataFrame, y: pd.Series, fields=FIELDS) -> pd.DataFrame:
    """Rank fields by single-feature CV AUC, mutual information (nats) and IV."""
    enc = df[fields].copy()
    discrete = []
    for c in fields:
        if c in NUMERIC_COLS:
            discrete.append(False)
        else:
            enc[c] = enc[c].astype("category").cat.codes
            discrete.append(True)
    mi = mutual_info_classif(enc, df.y, discrete_features=discrete, random_state=RANDOM_STATE)
    rows = []
    for c, m in zip(fields, mi):
        iv = iv_woe(df, c)[1]
        rows.append({"field": c, "cv_auc": round(single_feature_auc(X, y, c), 4), "mutual_info": round(float(m), 5),
                     "iv": round(iv, 4), "iv_strength": iv_strength(iv), "levels": int(df[c].nunique())})
    out = pd.DataFrame(rows).sort_values("cv_auc", ascending=False).reset_index(drop=True)
    out.index += 1
    return out


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    """Bias-corrected Cramér's V between two categorical series (0 = independent, 1 = identical)."""
    tab = pd.crosstab(a, b)
    if min(tab.shape) < 2:
        return 0.0
    chi2 = chi2_contingency(tab, correction=False)[0]
    n = tab.values.sum()
    r, k = tab.shape
    phi2 = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    return float(np.sqrt(phi2 / max(1e-12, min(kc - 1, rc - 1))))


def vif(df_num: pd.DataFrame) -> pd.Series:
    """Variance inflation factor 1 / (1 - R^2) of each column regressed on the others."""
    out = {}
    for c in df_num.columns:
        others = df_num.drop(columns=c)
        r2 = LinearRegression().fit(others, df_num[c]).score(others, df_num[c])
        out[c] = 1 / max(1e-12, 1 - r2)
    return pd.Series(out, name="VIF").round(2)


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #
def pct_axis(ax, axis: str = "y") -> None:
    """Format an axis as percent."""
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(mtick.PercentFormatter(decimals=None))


def inr_axis(ax, axis: str = "x") -> None:
    """Format an axis in INR thousands (e.g. 90k)."""
    fmt = mtick.FuncFormatter(lambda v, _: f"{v / 1000:,.0f}k")
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(fmt)


def ci_err(tbl: pd.DataFrame) -> list[np.ndarray]:
    """Error-bar lengths below/above the rate, clipped at 0 (floating-point dust at 0%)."""
    return [np.clip(tbl.rate - tbl.ci_low, 0, None).values, np.clip(tbl.ci_high - tbl.rate, 0, None).values]


def markdown_table(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub markdown table (no tabulate dependency)."""
    cols = [df.index.name or ""] + [str(c) for c in df.columns]
    rows = [[str(i)] + [str(v) for v in r] for i, r in zip(df.index, df.itertuples(index=False))]
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(r) + " |" for r in rows])


def rate_bar(ax, tbl: pd.DataFrame, title: str, xlabel: str, overall: float | None = None,
             rotate: int = 0) -> None:
    """Decline-rate bars with 95% Wilson CI, row counts on top and small groups greyed."""
    x = np.arange(len(tbl))
    colors = [GREY if s else BASE for s in tbl.small_n]
    ax.bar(x, tbl.rate, color=colors, width=0.7)
    ax.errorbar(x, tbl.rate, yerr=ci_err(tbl),
                fmt="none", ecolor="#333333", capsize=3, lw=1)
    # Scale to well-populated groups so a tiny group's huge CI does not flatten the chart.
    big = tbl[~tbl.small_n]
    top = float((big if len(big) else tbl).ci_high.max())
    for xi, (n, r, s) in enumerate(zip(tbl.n, tbl.ci_high, tbl.small_n)):
        ax.text(xi, min(r, top * 1.1) + top * 0.03, f"n={n:,}" + ("\n(too few)" if s else ""), ha="center", fontsize=7)
    if overall is not None:
        ax.axhline(overall, color=DECLINE, ls="--", lw=1, label=f"overall {overall:.1f}%")
        ax.legend(loc="upper left", fontsize=7, frameon=False)
    ax.set_xticks(x, tbl.index, rotation=rotate, ha="right" if rotate else "center", fontsize=8)
    ax.set_ylim(0, top * 1.25)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Decline rate (%)")
    pct_axis(ax)


SAVED: list[str] = []


def save(fig, name: str, caption: str) -> Path:
    """Save a figure at 150 dpi with a mandatory takeaway caption under it."""
    if not caption or not caption.strip():
        raise ValueError("Every chart needs a takeaway caption.")
    for ax in fig.axes:
        if ax.has_data() and not (ax.get_xlabel() or ax.get_ylabel() or ax.get_title()):
            raise ValueError(f"{name}: an axis has no label or title.")
    fig.text(0.01, -0.01, "\n".join(textwrap.wrap("Takeaway: " + caption, 150)), ha="left", va="top",
             fontsize=9, style="italic", color="#333333")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    SAVED.append(name)
    return path
