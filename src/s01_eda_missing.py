"""Cleaning log, EDA on training rows with gaps, missingness mechanism, imputation comparison."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer
from statsmodels.graphics.mosaicplot import mosaic
from statsmodels.stats.multitest import multipletests

from common import *

sns.set_theme(style="whitegrid", font="Times New Roman")


def little_test(X, n_iter=500, tol=1e-7):
    """Little's (1988) MCAR test with EM estimates of mean and covariance."""
    X = np.asarray(X, float)
    X = (X - np.nanmean(X, 0)) / np.nanstd(X, 0)
    n, p = X.shape
    M = np.isnan(X)
    mu, S = np.zeros(p), np.eye(p)
    pats, inv = np.unique(M, axis=0, return_inverse=True)
    for _ in range(n_iter):
        T1, T2 = np.zeros(p), np.zeros((p, p))
        for k, m in enumerate(pats):
            R = X[inv == k].copy()
            o = ~m
            C = np.zeros((p, p))
            if m.any():
                B = S[np.ix_(m, o)] @ np.linalg.pinv(S[np.ix_(o, o)])
                R[:, m] = mu[m] + (R[:, o] - mu[o]) @ B.T
                C[np.ix_(m, m)] = S[np.ix_(m, m)] - B @ S[np.ix_(o, m)]
            T1 += R.sum(0)
            T2 += R.T @ R + len(R) * C
        mu_new = T1 / n
        S_new = T2 / n - np.outer(mu_new, mu_new)
        done = max(np.abs(mu_new - mu).max(), np.abs(S_new - S).max()) < tol
        mu, S = mu_new, S_new
        if done:
            break
    d2, df = 0.0, -p
    for k, m in enumerate(pats):
        o = ~m
        if not o.any():
            continue
        R = X[inv == k][:, o]
        diff = R.mean(0) - mu[o]
        d2 += len(R) * diff @ np.linalg.pinv(S[np.ix_(o, o)]) @ diff
        df += o.sum()
    return float(d2), int(df), float(stats.chi2.sf(d2, df))


def cramers_v(tab):
    chi2, p, dof, exp = stats.chi2_contingency(tab, correction=False)
    n = tab.to_numpy().sum()
    return chi2, p, dof, np.sqrt(chi2 / (n * (min(tab.shape) - 1))), exp.min()


full, miss, tr, te = load()
_, log = tidy()
Tr = miss.loc[tr]                     # EDA sees training rows only, with gaps
res = {"cleaning": log, "n_train": len(tr), "n_test": len(te),
       "top10_train": int(Tr[TARGET].sum()), "top10_test": int(full.loc[te, TARGET].sum()),
       "top10_rate": float(full[TARGET].mean())}
res["missing_cell_pct_all"] = float(miss[CAT + NUM].isna().mean().mean() * 100)
res["missing_cell_pct_affected"] = float(miss[MISSING_VARS].isna().mean().mean() * 100)
res["complete_rows_pct"] = float((~miss[CAT + NUM].isna().any(axis=1)).mean() * 100)

# ---------- univariate ----------
desc = pd.DataFrame({
    "missing_pct": Tr[NUM].isna().mean() * 100, "mean": Tr[NUM].mean(), "sd": Tr[NUM].std(),
    "median": Tr[NUM].median(), "min": Tr[NUM].min(), "max": Tr[NUM].max(), "skew": Tr[NUM].skew(),
    "outliers_iqr": [int(((Tr[c] < Tr[c].quantile(.25) - 1.5 * (Tr[c].quantile(.75) - Tr[c].quantile(.25))) |
                          (Tr[c] > Tr[c].quantile(.75) + 1.5 * (Tr[c].quantile(.75) - Tr[c].quantile(.25)))).sum())
                     for c in NUM]})
desc.to_csv(TAB / "descriptives.csv")

show = ["ly_final_vote", "ly_sf_vote", "loudness", "danceability", "total_words", "spectral_energy",
        "joy", "length_s"]
fig, axes = plt.subplots(2, 4, figsize=(10, 3.6))
for ax, c in zip(axes.flat, show):
    sns.histplot(Tr[c], ax=ax, bins=25, color="#31688e")
    ax.set_title(c, fontsize=11)
    ax.set_xlabel("")
    ax.set_ylabel("")
plt.tight_layout()
plt.savefig(FIG / "hist.png", dpi=220)
plt.close()

fig, axes = plt.subplots(2, 3, figsize=(10, 4.8))
for ax, c in zip(axes.flat, ["ly_final_vote", "ly_sf_vote", "ly_final_recip", "loudness", "total_words", "joy"]):
    sns.boxplot(data=Tr, x=TARGET, y=c, ax=ax, color="#d9e6f2", fliersize=0)
    sns.stripplot(data=Tr, x=TARGET, y=c, ax=ax, size=1.8, alpha=.45, jitter=.28, color="#1f3b57")
    ax.set_xlabel("Top-10 (0 = no, 1 = yes)")
    ax.set_ylabel(c)
plt.tight_layout()
plt.savefig(FIG / "box.png", dpi=220)
plt.close()

# ---------- bivariate, continuous ----------
corr = Tr[NUM].corr(method="spearman")
pairs = corr.where(np.triu(np.ones(corr.shape, bool), 1)).stack()
res["high_corr"] = [[a, b, float(v)] for (a, b), v in pairs[pairs.abs() > .6].sort_values(key=abs, ascending=False).items()]
cv_ = ["ly_final_vote", "ly_final_recip", "ly_sf_vote", "ly_sf_recip", "total_words", "type_token_ratio",
       "compression_ratio", "anger", "fear", "dissonance", "spectral_centroid", "danceability", "onset_rate",
       "loudness", "spectral_energy"]
fig, ax = plt.subplots(figsize=(5.2, 4.6))
sns.heatmap(corr.loc[cv_, cv_], cmap="RdBu_r", center=0, vmin=-1, vmax=1, annot=corr.loc[cv_, cv_] * 100,
            fmt=".0f", annot_kws={"size": 6}, ax=ax, cbar=False)
ax.tick_params(labelsize=8)
plt.tight_layout()
plt.savefig(FIG / "corr.png", dpi=260)
plt.close()

fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
for ax, (a, b) in zip(axes, [("ly_final_vote", "ly_final_recip"), ("spectral_energy", "loudness"),
                             ("total_words", "compression_ratio")]):
    sns.scatterplot(data=Tr, x=a, y=b, hue=TARGET, ax=ax, s=12, alpha=.7, legend=(ax is axes[0]))
plt.tight_layout()
plt.savefig(FIG / "scatter.png", dpi=220)
plt.close()

# ---------- bivariate, categorical ----------
rows = []
for c in CAT:
    tab = pd.crosstab(Tr[c], Tr[TARGET])
    chi2, p, dof, v, emin = cramers_v(tab)
    rows.append({"variable": c, "chi2": chi2, "df": dof, "p": p, "cramers_v": v, "min_expected": emin})
assoc = pd.DataFrame(rows)
assoc["p_bh"] = multipletests(assoc.p, method="fdr_bh")[1]
assoc.to_csv(TAB / "cat_assoc.csv", index=False)

odds = []
for c in CAT:
    for lv in sorted(Tr[c].dropna().unique()):
        s = Tr[Tr[c].notna()]
        a = ((s[c] == lv) & (s[TARGET] == 1)).sum()
        b = ((s[c] == lv) & (s[TARGET] == 0)).sum()
        cc = ((s[c] != lv) & (s[TARGET] == 1)).sum()
        d_ = ((s[c] != lv) & (s[TARGET] == 0)).sum()
        orr = (a * d_) / (b * cc)
        se = np.sqrt(1 / a + 1 / b + 1 / cc + 1 / d_)
        odds.append({"variable": c, "level": lv, "n": int(a + b), "top10_pct": 100 * a / (a + b), "or": orr,
                     "lo": orr * np.exp(-1.96 * se), "hi": orr * np.exp(1.96 * se)})
pd.DataFrame(odds).to_csv(TAB / "odds.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, c in zip(axes, ["semi_final", "region"]):
    data = Tr[[c, TARGET]].dropna().astype({TARGET: str}).sort_values([c, TARGET])
    short = {"Nordic-Baltic": "Nord.", "Western": "West.", "Mediterranean": "Medit.",
             "Balkan": "Balkan", "Eastern": "East."}
    data[c] = data[c].replace(short)
    mosaic(data, [c, TARGET], ax=ax, gap=.015, labelizer=lambda k: "Top-10" if k[1] == "1" else "",
           properties=lambda k: {"color": "#31688e" if k[1] == "1" else "#d9e6f2"})
    ax.set_title(c)
plt.tight_layout()
plt.savefig(FIG / "mosaic.png", dpi=220)
plt.close()

# ---------- missingness mechanism ----------
mech = []
for c in MISSING_VARS:
    r = Tr[c].isna().astype(int)
    u, p_year = stats.mannwhitneyu(Tr.year[r == 1], Tr.year[r == 0])
    p_sf = stats.chi2_contingency(pd.crosstab(Tr.semi_final, r))[1]
    p_y = stats.chi2_contingency(pd.crosstab(Tr[TARGET], r))[1]
    mech.append({"variable": c, "missing_pct": 100 * r.mean(), "year_obs": Tr.year[r == 0].mean(),
                 "year_mis": Tr.year[r == 1].mean(), "p_year": p_year, "p_semi": p_sf, "p_target": p_y,
                 "truth": "MAR" if c in MAR_VARS else "MCAR"})
mech = pd.DataFrame(mech)
mech["p_year_bh"] = multipletests(mech.p_year, method="fdr_bh")[1]
mech.to_csv(TAB / "mechanism.csv", index=False)

num_tr = Tr[["year"] + [c for c in MISSING_VARS if c in NUM]]
res["little_all"] = little_test(num_tr)
res["little_mcar_only"] = little_test(Tr[["year"] + [c for c in MCAR_VARS if c in NUM]])

fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1.5, 1]})
sns.heatmap(miss.sort_values("year")[MISSING_VARS].isna(), cbar=False, ax=axes[0], cmap=["#eeeeee", "#1f3b57"],
            yticklabels=False)
axes[0].set_ylabel("entries, sorted by year")
axes[0].tick_params(axis="x", labelsize=8)
by = pd.DataFrame({"MAR variables": Tr[list(MAR_VARS)].isna().mean(axis=1),
                   "MCAR variables": Tr[list(MCAR_VARS)].isna().mean(axis=1), "year": Tr.year})
(by.groupby("year").mean() * 100).plot(ax=axes[1], marker="o", ms=3)
axes[1].set_ylabel("missing (%)")
plt.tight_layout()
plt.savefig(FIG / "missing.png", dpi=220)
plt.close()

# ---------- imputation comparison (training rows) ----------
X, _ = xy(miss, tr)
truth = full.loc[tr]
ch = ChainedImputer(method="simple").fit(X)
num_mis = [c for c in MISSING_VARS if c in NUM]


def numeric_matrix(frame):
    M, _ = ch._design(frame.assign(**{c: frame[c] for c in NUM}))
    M = pd.DataFrame(M[:, :len(NUM)], columns=NUM, index=frame.index)
    dummies = pd.get_dummies(frame[["semi_final", "region", "language", "key_scale"]]).astype(float)
    return pd.concat([M, dummies], axis=1)


def back(arr, cols):
    out = X.copy()
    z = pd.DataFrame(arr, columns=cols, index=X.index)[NUM]
    out[NUM] = z * ch.scale_ + ch.center_
    out["topic"] = X.topic.fillna(ch.mode_["topic"])
    return out


Z = numeric_matrix(X.fillna({"topic": "love"}))
imputed = {
    "Median/mode": ch.transform(X),
    "k-NN (k=10)": back(KNNImputer(n_neighbors=10, weights="distance").fit_transform(Z), Z.columns),
    "Regression": back(IterativeImputer(random_state=SEED, max_iter=20).fit_transform(Z), Z.columns),
    "MICE (stochastic)": back(IterativeImputer(random_state=SEED, max_iter=20, sample_posterior=True)
                              .fit_transform(Z), Z.columns),
    "PMM (chained)": ChainedImputer("pmm").fit(X).transform(X),
}
comp = []
obs_corr = X[NUM].corr()
for name, imp in imputed.items():
    nrmse, ks, sd = [], [], []
    for c in num_mis:
        m = X[c].isna()
        nrmse.append(np.sqrt(((imp.loc[m, c] - truth.loc[m, c]) ** 2).mean()) / truth[c].std())
        ks.append(stats.ks_2samp(X[c].dropna(), imp[c]).statistic)
        sd.append(imp[c].std() / X[c].std())
    comp.append({"method": name, "nrmse": np.mean(nrmse), "ks_max": max(ks), "ks_mean": np.mean(ks),
                 "sd_ratio": np.mean(sd), "corr_dev": float((imp[NUM].corr() - obs_corr).abs().to_numpy().max())})
pd.DataFrame(comp).to_csv(TAB / "imputation.csv", index=False)

pmm = imputed["PMM (chained)"]
dist = []
for c in num_mis:
    k = stats.ks_2samp(X[c].dropna(), pmm[c])
    dist.append({"variable": c, "mean_before": X[c].mean(), "mean_after": pmm[c].mean(),
                 "sd_before": X[c].std(), "sd_after": pmm[c].std(), "ks_d": k.statistic, "ks_p": k.pvalue})
pd.DataFrame(dist).to_csv(TAB / "before_after.csv", index=False)
res["topic_love_before"] = float((X.topic.dropna() == "love").mean())
res["topic_love_after"] = float((pmm.topic == "love").mean())

fig, axes = plt.subplots(2, 4, figsize=(10, 4.4))
for ax, c in zip(axes.flat, ["danceability", "loudness", "spectral_energy", "bpm", "total_words",
                             "type_token_ratio", "joy", "dynamic_complexity"]):
    sns.kdeplot(X[c].dropna(), ax=ax, label="observed", lw=2.2, color="#1f3b57")
    sns.kdeplot(pmm[c], ax=ax, label="after PMM", lw=1.6, ls="--", color="#e4572e")
    sns.kdeplot(imputed["Median/mode"][c], ax=ax, label="median", lw=1, ls=":", color="#777777")
    ax.set_title(c, fontsize=11)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_yticks([])
axes[0, 0].legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG / "impute.png", dpi=220)
plt.close()

save_json("eda.json", res)
print(json.dumps(res, indent=1, default=float))
for f in ["descriptives", "cat_assoc", "odds", "mechanism", "imputation", "before_after"]:
    print("\n##", f)
    print(pd.read_csv(TAB / f"{f}.csv").round(3).to_string(index=False))
