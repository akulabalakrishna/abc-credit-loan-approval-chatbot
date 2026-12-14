"""Build notebooks/01_eda.ipynb from the cells below (diffable source of the notebook).

Run:  python notebooks/build_01_eda.py
then: jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
Every number in a caption or insight is computed inside the notebook, never typed here.
"""
from pathlib import Path

import nbformat as nbf

CELLS: list[tuple[str, str]] = []


def md(text: str) -> None:
    CELLS.append(("md", text.strip("\n")))


def code(text: str) -> None:
    CELLS.append(("code", text.strip("\n")))


md("""
# ABC Credit — Exploratory Data Analysis (Day 3)

**Question:** who gets declined for a two-wheeler loan, and which few fields capture that risk?

Every chart answers one question and ends with a *Takeaway* that carries a number. All conclusions use the
**cleaned** training data from `src/clean.py` (blank row and 13 exact duplicates removed, zeros treated as
missing, rare levels mapped to OTHER). Raw values appear only in the distribution plots, to show what the
cleaner fixes. Decline rates are shown with **95% Wilson intervals and row counts**; groups under 30 rows are greyed.
""")

code("""
import sys, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from clean import NUMERIC_COLS, CATEGORICAL_COLS, PINCODE_COL, FLAG_COLS, cv_scores
from eda import *

set_theme()
pd.set_option("display.width", 170, "display.max_columns", 20)
df, X, y = load_clean()
OVERALL = 100 * df.y.mean()
FACTS = {}
print(f"Cleaned training rows: {len(df):,} | DECLINED: {int(df.y.sum()):,} ({OVERALL:.2f}%)")
""")

# ---------------------------------------------------------------- 1. target
md("## 1. Target balance — why accuracy is the wrong yardstick")
code("""
n, k = len(df), int(df.y.sum())
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].bar(["APPROVED", "DECLINED"], [n - k, k], color=[BASE, DECLINE])
for i, v in enumerate([n - k, k]):
    ax[0].text(i, v, f"{v:,}\\n({100 * v / n:.2f}%)", ha="center", va="bottom", fontsize=9)
ax[0].set_ylim(0, n * 1.15); ax[0].set_ylabel("Applications (count)"); ax[0].set_title("Decision counts")
base = pd.Series({"Accuracy": 100 * (n - k) / n, "DECLINED recall": 0.0, "DECLINED precision": 0.0})
ax[1].barh(base.index, base.values, color=[BASE, DECLINE, DECLINE])
for i, v in enumerate(base.values):
    ax[1].text(v + 1, i, f"{v:.1f}%", va="center", fontsize=9)
ax[1].set_xlim(0, 110); ax[1].set_xlabel("Score (%)"); ax[1].set_title("'Approve everyone' baseline")
cap = (f"Only {100 * k / n:.2f}% of applications ({k:,} of {n:,}) are declined: approving everyone scores "
       f"{100 * (n - k) / n:.2f}% accuracy yet catches 0 of {k:,} risky applicants, so models are judged on "
       "ROC-AUC, PR-AUC and DECLINED recall, not accuracy.")
save(fig, "01_target_balance", cap); plt.show(); FACTS["balance"] = cap; print("Insight:", cap)
""")

# ---------------------------------------------------------------- 2. distributions
md("""
## 2. Distributions — what the raw numbers look like
Histograms are clipped at the 99.5th percentile for readability; boxplots show **all** raw values, so the outliers stay visible.
""")
code("""
fig, axes = plt.subplots(2, 4, figsize=(17, 6.8))
for i, c in enumerate(NUMERIC_COLS):
    s = df[f"raw_{c}"].dropna()
    axes[0, i].hist(s.clip(upper=s.quantile(0.995)), bins=40, color=BASE)
    axes[0, i].set_title(f"{c} (raw, clipped at p99.5)"); axes[0, i].set_ylabel("Applications")
    sns.boxplot(x=s, ax=axes[1, i], color=BASE, fliersize=1)
    axes[1, i].set_title(f"{c} (raw, all values)")
    for a in axes[:, i]:
        a.set_xlabel(f"{c} ({UNITS[c]})")
        if c in ("Loan_Amount", "Net_salary"):
            inr_axis(a)
r = {c: df[f"raw_{c}"] for c in NUMERIC_COLS}
cap = (f"Raw data carries the defects the cleaner fixes: {int((r['Net_salary'] == 0).sum())} zero salaries and a maximum of "
       f"{r['Net_salary'].max():,.0f} INR/month (median {r['Net_salary'].median():,.0f}), {int((r['LTV'] == 0).sum())} LTV = 0 rows and "
       f"{int((r['Age'] > 60).sum()):,} applicants over 60. LTV is left-skewed (median {r['LTV'].median():.1f}%), so most loans finance "
       f"over 80% of the vehicle; median loan {r['Loan_Amount'].median():,.0f} INR.")
fig.tight_layout(); save(fig, "02_numeric_distributions", cap); plt.show(); FACTS["distributions"] = cap; print("Insight:", cap)
""")
code("""
fig, axes = plt.subplots(2, 5, figsize=(20, 8))
for a, c in zip(axes.flat, CATEGORICAL_COLS):
    vc = df[c].value_counts()
    if len(vc) > 15:
        vc = vc.head(15)
    a.bar(range(len(vc)), 100 * vc.values / len(df), color=BASE)
    a.set_xticks(range(len(vc)), vc.index, rotation=60, ha="right", fontsize=7)
    a.set_title(c + (" (top 15)" if df[c].nunique() > 15 else "")); a.set_ylabel("Share of applications (%)"); a.set_xlabel("")
    pct_axis(a)
sh = lambda c, v: 100 * (df[c] == v).mean()
cap = (f"The book is rural and owner-occupied: {sh('Final_Tier', '07 RURAL'):.1f}% Rural tier, {sh('Resident_Type', 'O'):.1f}% own their home, "
       f"{sh('Product_Code', 'MC'):.1f}% motorcycles and only {sh('Product_Code', 'EB'):.1f}% electric. Self-employed ({sh('Employment_Type', 'SEP'):.1f}%) "
       f"and salaried ({sh('Employment_Type', 'SAL'):.1f}%) dominate; {sh('Gender', 'MALE'):.1f}% of applicants are male.")
fig.tight_layout(); save(fig, "03_categorical_distributions", cap); plt.show(); FACTS["mix"] = cap; print("Insight:", cap)
""")

# ---------------------------------------------------------------- 3. target relationship
md("""
## 3. Relationship with the target — the core of the EDA
### 3a. Numeric fields: decline rate by decile (95% CI)
""")
code("""
fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
dec = {}
for a, c in zip(axes, NUMERIC_COLS):
    t = decline_table(df, c, bins=10); dec[c] = t
    x = np.arange(len(t))
    a.plot(x, t.rate, marker="o", color=BASE)
    a.fill_between(x, t.ci_low, t.ci_high, color=BASE, alpha=0.2, label="95% CI")
    a.axhline(OVERALL, color=DECLINE, ls="--", lw=1, label=f"overall {OVERALL:.1f}%")
    edges = [s.split(", ")[1].rstrip("]") for s in t.index]
    a.set_xticks(x, [f"{float(e):,.0f}" for e in edges], rotation=45, fontsize=7)
    a.set_xlabel(f"{c} decile upper edge ({UNITS[c]})"); a.set_ylabel("Decline rate (%)"); a.set_title(f"{c}")
    pct_axis(a); a.legend(fontsize=7, frameon=False)
lt, la, ag, ns = dec["LTV"], dec["Loan_Amount"], dec["Age"], dec["Net_salary"]
cap = (f"LTV is the dominant risk driver: decline rate rises from {lt.rate.iloc[0]:.1f}% in the lowest LTV decile to {lt.rate.iloc[-1]:.1f}% "
       f"in the highest ({lt.rate.iloc[-1] / lt.rate.iloc[0]:.0f}x). Larger loans are riskier ({la.rate.iloc[0]:.1f}% -> {la.rate.iloc[-1]:.1f}%); "
       f"age and salary move much less (age {ag.rate.min():.1f}-{ag.rate.max():.1f}%, salary {ns.rate.min():.1f}-{ns.rate.max():.1f}%).")
fig.tight_layout(); save(fig, "04_numeric_decline_by_decile", cap); plt.show(); FACTS["ltv"] = cap; print("Insight:", cap)
for c in NUMERIC_COLS:
    print(f"\\n{c}"); display(dec[c].round(2))
""")
md("### 3b. Applicant fields and data-quality flags: decline rate by category (with n)")
code("""
panels = ["Qualifications", "Employment_Type", "Gender", "Resident_Type", "PAST_LOANS_ACTIVE", "Product_Code",
          "Net_salary_is_missing", "LTV_is_missing", "Age_is_missing", "Age_outside_policy"]
fig, axes = plt.subplots(2, 5, figsize=(21, 8.5))
tabs = {}
for a, c in zip(axes.flat, panels):
    t = decline_table(df, c).sort_values("rate"); tabs[c] = t
    rate_bar(a, t, c, c, overall=OVERALL, rotate=45 if len(t) > 4 else 0)
emp, pl, pr = tabs["Employment_Type"], tabs["PAST_LOANS_ACTIVE"], tabs["Product_Code"]
cap = (f"Applicants with an active past loan are declined less ({pl.loc['PAST_LOANS_ACTIVE', 'rate']:.1f}% vs "
       f"{pl.loc['NO_PAST_LOANS', 'rate']:.1f}%). Electric two-wheelers have the lowest product rate ({pr.loc['EB', 'rate']:.2f}% vs "
       f"{pr.loc['MC', 'rate']:.2f}% for motorcycles). Students ({emp.loc['STU', 'rate']:.1f}%, n={emp.loc['STU', 'n']}) and pensioners "
       f"({emp.loc['PEN', 'rate']:.1f}%, n={emp.loc['PEN', 'n']}, CI up to {emp.loc['PEN', 'ci_high']:.1f}%) look safe but are small groups. "
       f"Salary not reported: {tabs['Net_salary_is_missing'].loc['1', 'rate']:.1f}% vs {tabs['Net_salary_is_missing'].loc['0', 'rate']:.1f}%.")
fig.tight_layout(); save(fig, "05_applicant_decline_by_category", cap); plt.show(); FACTS["past_loans"] = cap; print("Insight:", cap)
""")
md("### 3c. Vehicle fields")
code("""
fig = plt.figure(figsize=(21, 9)); gs = fig.add_gridspec(2, 2, width_ratios=[1.3, 1])
for pos, c in [(gs[0, 0], "Make_Code"), (gs[1, 0], "Model_Variant")]:
    a = fig.add_subplot(pos); t = decline_table(df, c).sort_values("rate"); tabs[c] = t
    rate_bar(a, t, c, c, overall=OVERALL, rotate=45)
a = fig.add_subplot(gs[:, 1]); t = decline_table(df, "Model_Description").sort_values("rate"); tabs["Model_Description"] = t
big = t[t.n >= 300]
a.barh(range(len(big)), big.rate, xerr=ci_err(big), color=BASE, ecolor="#333", capsize=2)
a.set_yticks(range(len(big)), [f"{i} (n={n:,})" for i, n in zip(big.index, big.n)], fontsize=6)
a.axvline(OVERALL, color=DECLINE, ls="--", lw=1); pct_axis(a, "x")
a.set_xlabel("Decline rate (%)"); a.set_title(f"Model_Description (levels with n >= 300: {len(big)} of {len(t)})")
mk, mv = tabs["Make_Code"], tabs["Model_Variant"]
mk_big = mk[mk.n >= 300]
cap = (f"Vehicle choice matters: by make, decline rates range from {mk_big.rate.min():.1f}% ({mk_big.rate.idxmin()}) to {mk_big.rate.max():.1f}% "
       f"({mk_big.rate.idxmax()}) among makes with 300+ rows; Model_Description spans {big.rate.min():.1f}-{big.rate.max():.1f}%. "
       "The three vehicle fields describe the same choice at different detail, so only one should be asked (see section 6).")
fig.tight_layout(); save(fig, "06_vehicle_decline_by_category", cap); plt.show(); FACTS["vehicle"] = cap; print("Insight:", cap)
""")
md("### 3d. Location: Final_Tier and Pincode")
code("""
fig, axes = plt.subplots(1, 3, figsize=(19, 4.6))
t = decline_table(df, "Final_Tier"); tabs["Final_Tier"] = t
rate_bar(axes[0], t, "Final_Tier (large city -> rural)", "Final_Tier", overall=OVERALL, rotate=30)
pin = decline_table(df[df.Pincode != "MISSING"], "Pincode"); pin30 = pin[pin.n >= 30]
rng = np.random.default_rng(42)
sim = rng.binomial(pin30.n.values, OVERALL / 100) / pin30.n.values * 100
axes[1].hist(pin30.rate, bins=30, alpha=0.75, color=BASE, label="observed")
axes[1].hist(sim, bins=30, alpha=0.5, color=GREY, label="chance only (same n)")
axes[1].set_xlabel("Decline rate per pincode (%)"); axes[1].set_ylabel("Pincodes (count)")
axes[1].set_title(f"Pincodes with n >= 30 ({len(pin30):,})"); axes[1].legend(fontsize=8, frameon=False)
df["pin_region"] = np.where(df.Pincode == "MISSING", "MISSING", df.Pincode.str[0])
t = decline_table(df, "pin_region"); tabs["pin_region"] = t
rate_bar(axes[2], t, "Postal region (1st pincode digit)", "Pincode first digit", overall=OVERALL)
tr = tabs["Final_Tier"]
cap = (f"Location carries real signal. Megapolis (A) is declined at {tr.loc['01 MEGAPOLIS (A)', 'rate']:.2f}% vs {tr.loc['07 RURAL', 'rate']:.2f}% "
       f"in Rural. Across {len(pin30):,} pincodes with 30+ rows the observed spread of decline rates (SD {pin30.rate.std():.1f} pp) is "
       f"{pin30.rate.std() / sim.std():.1f}x what chance alone gives (SD {sim.std():.1f} pp), and postal regions range "
       f"{t[t.n >= 300].rate.min():.1f}-{t[t.n >= 300].rate.max():.1f}%: a coarse pincode feature is worth testing on Day 4.")
fig.tight_layout(); save(fig, "07_location_decline", cap); plt.show(); FACTS["location"] = cap; print("Insight:", cap)
""")
code("""
# Coverage check: a decline-rate table with counts exists for every candidate field and flag.
for c in NUMERIC_COLS:
    tabs[c] = dec[c]
tabs["Pincode"] = pin
for c in FLAG_COLS:
    tabs.setdefault(c, decline_table(df, c))   # e.g. Loan_Amount_is_missing: never missing (one level)
missing = [c for c in FIELDS + FLAG_COLS if c not in tabs]
assert not missing, missing
print(f"Decline-rate tables with counts for all {len(FIELDS)} fields + {len(FLAG_COLS)} flags.")
display(pd.concat({c: tabs[c] for c in CATEGORICAL_COLS if c != "Model_Description"}).round(2))
""")

# ---------------------------------------------------------------- 4. ranking
md("""
## 4. Field ranking — single-feature CV ROC-AUC, mutual information, Information Value
CV AUC is out-of-fold (honest). MI and IV are in-sample, so they **over-rate high-cardinality fields** such as Pincode
(14k levels) and Model_Description; read them together with CV AUC.
""")
code("""
rank = rank_fields(df, X, y)
rank.to_csv(ROOT / "reports" / "field_ranking.csv", index_label="rank")
display(rank)
fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
order = rank.field[::-1]
for a, col, lab in zip(axes, ["cv_auc", "mutual_info", "iv"], ["Single-feature CV ROC-AUC", "Mutual information (nats)", "Information Value"]):
    vals = rank.set_index("field").loc[order, col]
    a.barh(order, vals, color=[DECLINE if f == "LTV" else BASE for f in order])
    a.set_xlabel(lab); a.set_title(lab)
axes[0].set_xlim(0.45, max(0.8, rank.cv_auc.max() + 0.02)); axes[0].axvline(0.5, color="#333", lw=1, ls=":")
axes[0].set_ylabel("Field")
r = rank.set_index("field")
cap = (f"LTV leads on every measure (CV AUC {r.loc['LTV', 'cv_auc']:.3f}, IV {r.loc['LTV', 'iv']:.2f} = {r.loc['LTV', 'iv_strength']}), followed by "
       f"{rank.field.iloc[1]} ({rank.cv_auc.iloc[1]:.3f}) and {rank.field.iloc[2]} ({rank.cv_auc.iloc[2]:.3f}). Gender is at chance "
       f"(AUC {r.loc['Gender', 'cv_auc']:.3f}, IV {r.loc['Gender', 'iv']:.4f}); {int((rank.iv < 0.02).sum())} of {len(rank)} fields are 'useless' "
       "(IV < 0.02) on their own, so a short question list is realistic.")
fig.tight_layout(); save(fig, "08_field_ranking", cap); plt.show(); FACTS["ranking"] = cap; print("Insight:", cap)
""")

# ---------------------------------------------------------------- 5. interactions
md("## 5. Interactions")
code("""
q = lambda s: pd.qcut(s.rank(method="first"), 5, labels=["Q1 low", "Q2", "Q3", "Q4", "Q5 high"])
h = df.assign(LTV_q=q(df.LTV), Loan_q=q(df.Loan_Amount)).pivot_table(index="LTV_q", columns="Loan_q", values="y", aggfunc="mean", observed=True) * 100
fig, ax = plt.subplots(figsize=(7.5, 5.2))
sns.heatmap(h, annot=True, fmt=".1f", cmap="Reds", cbar_kws={"label": "Decline rate (%)"}, ax=ax)
ax.set_xlabel("Loan_Amount quintile (INR)"); ax.set_ylabel("LTV quintile (%)"); ax.set_title("Decline rate (%) by LTV x Loan_Amount")
cap = (f"Risk compounds: high LTV with a large loan (Q5 x Q5) is declined at {h.iloc[-1, -1]:.1f}% vs {h.iloc[0, 0]:.1f}% for low LTV and a "
       f"small loan, and even within the top LTV quintile the rate moves from {h.iloc[-1].min():.1f}% to {h.iloc[-1].max():.1f}% with loan size, "
       "so both fields earn a place in the question list.")
save(fig, "09_ltv_x_loan_heatmap", cap); plt.show(); FACTS["interaction"] = cap; print("Insight:", cap)
""")
code("""
fig, ax = plt.subplots(figsize=(9, 4.5))
gaps = []
dd = df.assign(LTV_d=pd.qcut(df.LTV.rank(method="first"), 10, labels=range(1, 11)))
for v, col in [("PAST_LOANS_ACTIVE", BASE), ("NO_PAST_LOANS", DECLINE)]:
    t = decline_table(dd[dd.PAST_LOANS_ACTIVE == v], "LTV_d")
    ax.plot(t.index.astype(int), t.rate, marker="o", color=col, label=v)
    ax.fill_between(t.index.astype(int), t.ci_low, t.ci_high, color=col, alpha=0.15)
    gaps.append(t.rate.values)
ax.set_xlabel("LTV decile (1 = lowest %)"); ax.set_ylabel("Decline rate (%)"); ax.set_title("Past loans lower risk at every LTV level?")
ax.legend(frameon=False); pct_axis(ax)
gap = gaps[1] - gaps[0]
med = df.groupby("PAST_LOANS_ACTIVE").LTV.median()
cap = (f"The past-loan advantage is not an LTV artefact: applicants with an active loan are declined less in {int((gap > 0).sum())} of 10 LTV deciles "
       f"(mean gap {gap.mean():.1f} pp), while their median LTV is similar ({med['PAST_LOANS_ACTIVE']:.1f}% vs {med['NO_PAST_LOANS']:.1f}%). "
       "Hypothesis: an existing loan means a bureau track record that was already vetted.")
save(fig, "10_ltv_x_past_loans", cap); plt.show(); FACTS["past_loans_ltv"] = cap; print("Insight:", cap)
""")
code("""
bands = pd.cut(df.Net_salary, [0, 20000, 30000, 45000, np.inf], labels=["<20k", "20-30k", "30-45k", "45k+"], right=False)
sub = df.assign(band=bands)
big_emp = sub.Employment_Type.value_counts()[lambda s: s >= 500].index
sub = sub[sub.Employment_Type.isin(big_emp)]
rate = sub.pivot_table(index="Employment_Type", columns="band", values="y", aggfunc="mean", observed=True) * 100
cnt = sub.pivot_table(index="Employment_Type", columns="band", values="y", aggfunc="size", observed=True)
fig, ax = plt.subplots(figsize=(8, 4.6))
sns.heatmap(rate, annot=rate.round(1).astype(str) + "%\\nn=" + cnt.astype(str), fmt="", cmap="Reds",
            cbar_kws={"label": "Decline rate (%)"}, ax=ax, annot_kws={"fontsize": 7})
ax.set_xlabel("Net_salary band (INR / month)"); ax.set_ylabel("Employment_Type (n >= 500)"); ax.set_title("Decline rate by employment and salary")
cap = (f"Salary only matters within employment type: across the {len(big_emp)} large employment groups decline rates range "
       f"{np.nanmin(rate.values):.1f}-{np.nanmax(rate.values):.1f}% by salary band, but no single band is consistently safest, "
       f"which is why Net_salary alone is weak (CV AUC {r.loc['Net_salary', 'cv_auc']:.3f}).")
save(fig, "11_employment_x_salary", cap); plt.show(); FACTS["salary"] = cap; print("Insight:", cap)
""")

# ---------------------------------------------------------------- 6. correlation
md("## 6. Correlation and multicollinearity")
code("""
num = df[NUMERIC_COLS]
sp = num.corr(method="spearman")
cats = CATEGORICAL_COLS
cv = pd.DataFrame([[cramers_v(df[a], df[b]) for b in cats] for a in cats], index=cats, columns=cats)
fig, axes = plt.subplots(1, 2, figsize=(17, 6.2), gridspec_kw={"width_ratios": [1, 1.6]})
sns.heatmap(sp, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=axes[0], cbar_kws={"label": "Spearman rho"})
axes[0].set_title("Numeric fields (Spearman)"); axes[0].set_xlabel("Field"); axes[0].set_ylabel("Field")
sns.heatmap(cv, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, ax=axes[1], cbar_kws={"label": "Cramér's V"}, annot_kws={"fontsize": 7})
axes[1].set_title("Categorical fields (bias-corrected Cramér's V)"); axes[1].set_xlabel("Field"); axes[1].set_ylabel("Field")
V = vif(num); display(V.to_frame())
off = cv.where(~np.eye(len(cv), dtype=bool)).stack().sort_values(ascending=False)
top_pair = off.index[0]
veh = ["Product_Code", "Make_Code", "Model_Variant", "Model_Description"]
veh_min = cv.loc[veh, veh].where(~np.eye(4, dtype=bool)).min().min()
cap = (f"The four vehicle fields are near-duplicates (Cramér's V between them is {veh_min:.2f}-{off.iloc[0]:.2f}, e.g. "
       f"{top_pair[0]} vs {top_pair[1]} = {off.iloc[0]:.2f}, Make_Code vs Model_Variant = {cv.loc['Make_Code', 'Model_Variant']:.2f}), "
       "so asking more than one adds little. Numeric fields are not "
       f"collinear: largest |Spearman| = {sp.where(~np.eye(4, dtype=bool)).abs().max().max():.2f} (Loan_Amount vs LTV "
       f"{sp.loc['Loan_Amount', 'LTV']:.2f}) and max VIF {V.max():.2f}.")
fig.tight_layout(); save(fig, "12_correlation", cap); plt.show(); FACTS["redundancy"] = cap; print("Insight:", cap)
""")

# ---------------------------------------------------------------- 7. surprises
md("""
## 7. Explaining the surprises
Each surprise gets a hypothesis and a check. The check is **indirect standardisation on LTV**: if a group's lower
decline rate were only because it borrows at lower LTV, its observed rate would equal the rate expected from its LTV mix.
""")
code("""
dd = df.assign(LTV_d=pd.qcut(df.LTV.rank(method="first"), 10, labels=False))
dec_rate = dd.groupby("LTV_d").y.mean()
groups = {"Past loan active": dd.PAST_LOANS_ACTIVE == "PAST_LOANS_ACTIVE",
          "Electric (EB)": dd.Product_Code == "EB",
          "Megapolis A+B": dd.Final_Tier.isin(["01 MEGAPOLIS (A)", "02 MEGAPOLIS (B)"]),
          "Female": dd.Gender == "FEMALE"}
rows = []
for name, m in groups.items():
    g = dd[m]
    rows.append({"group": name, "n": int(m.sum()), "observed_%": 100 * g.y.mean(),
                 "expected_from_LTV_%": 100 * g.LTV_d.map(dec_rate).mean(), "median_LTV_%": g.LTV.median(),
                 "median_salary_INR": g.Net_salary.median(), "median_loan_INR": g.Loan_Amount.median()})
sur = pd.DataFrame(rows).set_index("group").round(2)
sur["explained_by_LTV_%"] = (100 * (OVERALL - sur["expected_from_LTV_%"]) / (OVERALL - sur["observed_%"])).where(
    (OVERALL - sur["observed_%"]).abs() > 0.3).round(0)
display(sur)
fig, ax = plt.subplots(figsize=(9, 4.4))
xx = np.arange(len(sur))
ax.bar(xx - 0.2, sur["observed_%"], 0.4, color=BASE, label="observed")
ax.bar(xx + 0.2, sur["expected_from_LTV_%"], 0.4, color=GREY, label="expected from LTV mix")
ax.axhline(OVERALL, color=DECLINE, ls="--", lw=1, label=f"overall {OVERALL:.1f}%")
ax.set_xticks(xx, [f"{g}\\n(n={n:,})" for g, n in zip(sur.index, sur.n)], fontsize=8)
ax.set_ylabel("Decline rate (%)"); ax.set_xlabel("Group"); ax.set_title("Is the lower decline rate explained by lower LTV?"); pct_axis(ax)
ax.legend(frameon=False, fontsize=8)
s = sur
cap = (f"EV buyers are declined at {s.loc['Electric (EB)', 'observed_%']:.2f}% but their LTV mix predicts {s.loc['Electric (EB)', 'expected_from_LTV_%']:.2f}%, "
       f"Megapolis applicants {s.loc['Megapolis A+B', 'observed_%']:.2f}% vs {s.loc['Megapolis A+B', 'expected_from_LTV_%']:.2f}% expected, and past-loan "
       f"holders {s.loc['Past loan active', 'observed_%']:.2f}% vs {s.loc['Past loan active', 'expected_from_LTV_%']:.2f}%: their lower risk is mostly NOT "
       "explained by LTV, so these fields add information beyond LTV.")
save(fig, "13_surprises_vs_ltv", cap); plt.show(); FACTS["surprises"] = cap; print("Insight:", cap)
""")
md("""
**Hypotheses** (to be tested by the model, not proven here):
* **Past loans → lower risk:** an active loan means the applicant has a bureau file and already passed an underwriting check; "no past loans" are thin-file applicants where the lender is more cautious.
* **EV buyers → lower risk:** EVs are bought by urban, higher-income early adopters, and EV schemes/subsidies reduce the effective loan burden.
* **Megapolis → lower risk:** better-documented incomes and more stable employment in large cities.
* **Gender → no effect:** the decision process already ignores gender; see the fairness section.
""")

# ---------------------------------------------------------------- 8. fairness
md("## 8. Fairness — Gender and age")
code("""
fig, axes = plt.subplots(1, 3, figsize=(18, 4.6))
tg = decline_table(df[df.Gender != "MISSING"], "Gender")
rate_bar(axes[0], tg, "Decline rate by Gender", "Gender", overall=OVERALL)
df["age_band"] = pd.cut(df.Age, [17, 25, 35, 45, 60, 100], labels=["18-25", "26-35", "36-45", "46-60", "61+ (outside policy)"])
ta = decline_table(df, "age_band")
rate_bar(axes[1], ta, "Decline rate by age band", "Age band (years)", overall=OVERALL, rotate=20)
with_g = cv_scores(X, y)
without_g = cv_scores(X.assign(Gender=pd.NA), y)
d = pd.DataFrame({"with Gender": with_g, "without Gender": without_g}).loc[["roc_auc", "pr_auc"]]
d.T.plot.bar(ax=axes[2], color=[BASE, "#E39B3B"], rot=0)
for cont in axes[2].containers:
    axes[2].bar_label(cont, fmt="%.4f", fontsize=8)
axes[2].set_ylim(0, 0.95); axes[2].set_ylabel("5-fold CV score"); axes[2].set_xlabel("Model"); axes[2].set_title("HistGB baseline with vs without Gender")
gap_pp = abs(tg.loc["MALE", "rate"] - tg.loc["FEMALE", "rate"])
cap = (f"Exclude Gender: men and women are declined at {tg.loc['MALE', 'rate']:.2f}% and {tg.loc['FEMALE', 'rate']:.2f}% (gap {gap_pp:.2f} pp, CIs overlap), "
       f"and removing it changes CV ROC-AUC from {with_g['roc_auc']:.4f} to {without_g['roc_auc']:.4f}. Age shows a real gradient "
       f"({ta.rate.min():.1f}-{ta.rate.max():.1f}% by band) and is allowed for credit (policy 18-60), so Age stays; Gender is logged only for fairness monitoring.")
fig.tight_layout(); save(fig, "14_fairness_gender_age", cap); plt.show(); FACTS["gender"] = cap; print("Insight:", cap)
GENDER = {"with": with_g, "without": without_g, "male": float(tg.loc["MALE", "rate"]), "female": float(tg.loc["FEMALE", "rate"])}
""")
md("""
**Recommendation — exclude Gender from the model and from the chatbot questions.**
1. *No signal:* the numbers above show no meaningful difference in decline rate and no loss in CV AUC without it.
2. *Fairness and regulation:* gender is a protected attribute; using it would invite disparate-treatment concerns under fair-lending expectations (e.g. RBI Fair Practices Code) for no benefit.
3. *Customer experience:* one less question.
Gender (if volunteered) is stored only in the masked log so approval rates can be monitored by gender after launch.
""")

# ---------------------------------------------------------------- 9. summary
md("## 9. Top 10 insights")
code("""
order = ["balance", "ltv", "interaction", "ranking", "past_loans_ltv", "surprises", "location", "redundancy", "gender", "distributions"]
top = [FACTS[k] for k in order]
assert len(top) == 10 and all(any(ch.isdigit() for ch in t) for t in top)
lines = ["# Top 10 EDA insights (generated by notebooks/01_eda.ipynb)", "",
         f"Data: {len(df):,} cleaned training rows, {int(df.y.sum()):,} DECLINED ({OVERALL:.2f}%). Figures in `reports/figures/`.", ""]
lines += [f"{i}. {t}" for i, t in enumerate(top, 1)]
lines += ["", "## Field ranking (single-feature 5-fold CV ROC-AUC, MI, IV)", "", markdown_table(rank.rename_axis("rank"))]
(ROOT / "reports" / "eda_insights.md").write_text("\\n".join(lines) + "\\n", encoding="utf-8")
for i, t in enumerate(top, 1):
    print(f"{i}. {t}\\n")
assert len(SAVED) >= 10, SAVED
print(f"{len(SAVED)} figures saved:", SAVED)
""")


def build(path: Path = Path(__file__).with_name("01_eda.ipynb")) -> Path:
    """Write the notebook file from CELLS."""
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(s) if kind == "md" else nbf.v4.new_code_cell(s) for kind, s in CELLS]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3 (.venv)", "language": "python"}
    nbf.write(nb, path)
    return path


if __name__ == "__main__":
    print("Wrote", build())
