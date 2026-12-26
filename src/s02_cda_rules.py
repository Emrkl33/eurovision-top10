"""Confirmatory tests (assumptions first), confounding checks and Apriori association rules."""
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.contingency_tables import StratifiedTable

from common import *

full, miss, tr, te = load()
X, y = xy(miss, tr)
imp = ChainedImputer("pmm").fit(X)
Ximp = imp.transform(X)
res = {}

# ---------- two groups: Top-10 vs rest (observed values only) ----------
rows = []
for c in [v for v in NUM if v != "year"]:
    a, b = X.loc[y == 1, c].dropna(), X.loc[y == 0, c].dropna()
    sh1, sh0 = stats.shapiro(a).pvalue, stats.shapiro(b).pvalue
    lev = stats.levene(a, b, center="median").pvalue
    normal = sh1 > .05 and sh0 > .05
    if normal:
        test = "Student t" if lev > .05 else "Welch t"
        p = stats.ttest_ind(a, b, equal_var=lev > .05).pvalue
    else:
        test = "Mann-Whitney"
        p = stats.mannwhitneyu(a, b).pvalue
    u = stats.mannwhitneyu(a, b).statistic
    rows.append({"variable": c, "shapiro_top": sh1, "shapiro_rest": sh0, "levene": lev, "test": test,
                 "p": p, "rank_biserial": 2 * u / (len(a) * len(b)) - 1,
                 "median_top": a.median(), "median_rest": b.median()})
two = pd.DataFrame(rows)
two["p_bh"] = multipletests(two.p, method="fdr_bh")[1]
two.sort_values("p").to_csv(TAB / "two_group.csv", index=False)

# ---------- k groups ----------
kw = []
for var, grp in [("ly_final_vote", "region"), ("loudness", "region"), ("ly_sf_vote", "semi_final"),
                 ("total_words", "language"), ("spectral_energy", "semi_final")]:
    s = X[[var, grp]].dropna()
    groups = {k: g[var].to_numpy() for k, g in s.groupby(grp)}
    resid = np.concatenate([g - g.mean() for g in groups.values()])
    sh = stats.shapiro(resid).pvalue
    lev = stats.levene(*groups.values(), center="median").pvalue
    if sh > .05 and lev > .05:
        test, p = "One-way ANOVA", stats.f_oneway(*groups.values()).pvalue
        H = stats.f_oneway(*groups.values()).statistic
    else:
        test = "Kruskal-Wallis"
        H, p = stats.kruskal(*groups.values())
    pairs = list(combinations(groups, 2))
    pp = [stats.mannwhitneyu(groups[a], groups[b]).pvalue for a, b in pairs]
    adj = multipletests(pp, method="holm")[1]
    kw.append({"variable": var, "group": grp, "shapiro_resid": sh, "levene": lev, "test": test,
               "stat": H, "p": p, "epsilon_sq": (H - len(groups) + 1) / (len(s) - len(groups)),
               "posthoc_sig": "; ".join(f"{a}>{b}" if np.median(groups[a]) >= np.median(groups[b]) else f"{b}>{a}"
                                        for (a, b), q in zip(pairs, adj) if q < .05),
               "medians": {k: round(float(np.median(v)), 3) for k, v in groups.items()}})
pd.DataFrame(kw).to_csv(TAB / "k_group.csv", index=False)

# ---------- paired: yearly means, Top-10 vs rest (removes year-to-year differences) ----------
paired = []
for c in ["ly_final_vote", "ly_sf_vote", "loudness", "total_words", "joy"]:
    m = X.assign(y=y, year=full.loc[tr, "year"]).groupby(["year", "y"])[c].mean().unstack()
    d = m[1] - m[0]
    sh = stats.shapiro(d).pvalue
    if sh > .05:
        test, p = "Paired t", stats.ttest_rel(m[1], m[0]).pvalue
    else:
        test, p = "Wilcoxon signed-rank", stats.wilcoxon(m[1], m[0]).pvalue
    paired.append({"variable": c, "pairs": len(d), "mean_diff": d.mean(), "shapiro_diff": sh,
                   "test": test, "p": p})
paired = pd.DataFrame(paired)
paired["p_bh"] = multipletests(paired.p, method="fdr_bh")[1]
paired.to_csv(TAB / "paired.csv", index=False)

# ---------- confounding: stratified 2x2 tables ----------
strat = {}
obs = X.assign(y=y)
for name, expo, by in [("minor_by_region", obs.key_scale == "minor", "region"),
                       ("minor_by_semi", obs.key_scale == "minor", "semi_final"),
                       ("history_by_semi", obs.ly_final_vote > 0, "semi_final"),
                       ("history_by_region", obs.ly_final_vote > 0, "region")]:
    tables = []
    for _, idx in obs.groupby(by).groups.items():
        e, t = expo.loc[idx].astype(int), obs.y.loc[idx]
        tables.append(np.array([[((e == 1) & (t == 1)).sum(), ((e == 1) & (t == 0)).sum()],
                                [((e == 0) & (t == 1)).sum(), ((e == 0) & (t == 0)).sum()]]))
    st = StratifiedTable(tables)
    t = sum(tables)
    strat[name] = {"crude_or": t[0, 0] * t[1, 1] / (t[0, 1] * t[1, 0]), "mh_or": st.oddsratio_pooled,
                   "cmh_p": st.test_null_odds().pvalue, "breslow_day_p": st.test_equal_odds().pvalue,
                   "ci": list(st.oddsratio_pooled_confint())}
res["stratified"] = strat


# ---------- association rules (Lecture 10) ----------
def itemize(Xo, cuts):
    """One transaction (set of items) per entry; numeric values cut at training terciles."""
    out = {}
    for c in CAT:
        for lv in sorted(set(Xo[c].dropna())):
            out[f"{c}={lv}"] = (Xo[c] == lv).to_numpy()
    for c, (q1, q2) in cuts.items():
        out[f"{c}=low"] = (Xo[c] <= q1).to_numpy()
        out[f"{c}=mid"] = ((Xo[c] > q1) & (Xo[c] <= q2)).to_numpy()
        out[f"{c}=high"] = (Xo[c] > q2).to_numpy()
    for c, name in [("ly_final_vote", "last_final"), ("ly_sf_vote", "last_semi")]:
        out[f"{name}=no_votes"] = (Xo[c] == 0).to_numpy()
        pos = cuts_pos[c]
        out[f"{name}=some_votes"] = ((Xo[c] > 0) & (Xo[c] <= pos)).to_numpy()
        out[f"{name}=many_votes"] = (Xo[c] > pos).to_numpy()
    return pd.DataFrame(out, index=Xo.index)


def apriori(B, min_sup, max_len):
    """Level-wise search: join frequent k-itemsets, prune by the anti-monotone property."""
    cols = {c: B[c].to_numpy() for c in B}
    level = {frozenset([c]): v.mean() for c, v in cols.items() if v.mean() >= min_sup}
    freq = dict(level)
    k = 1
    while level and k < max_len:
        keys = list(level)
        cand = set()
        for a, b in combinations(keys, 2):
            u = a | b
            if len(u) == k + 1 and all(frozenset(s) in level for s in combinations(u, k)):
                cand.add(u)
        level = {}
        for u in cand:
            variables = [i.split("=")[0] for i in u]
            if len(set(variables)) < len(variables):
                continue
            sup = np.logical_and.reduce([cols[i] for i in u]).mean()
            if sup >= min_sup:
                level[u] = sup
        freq.update(level)
        k += 1
    return freq


TERC = ["loudness", "danceability", "total_words", "spectral_energy", "joy"]
cuts = {c: tuple(X[c].quantile([1 / 3, 2 / 3])) for c in TERC}
cuts_pos = {c: X.loc[X[c] > 0, c].median() for c in ["ly_final_vote", "ly_sf_vote"]}
B = itemize(X, cuts)
B["result=Top10"] = (y == 1).to_numpy()
B["result=NotTop10"] = (y == 0).to_numpy()
freq = apriori(B, min_sup=.05, max_len=4)
Xte, yte = xy(miss, te)
Bte = itemize(Xte, cuts)

rules = []
base = y.mean()
for items, sup in freq.items():
    if "result=Top10" not in items or len(items) < 2:
        continue
    lhs = items - {"result=Top10"}
    sa = freq[lhs]
    conf = sup / sa
    mask = np.logical_and.reduce([B[i].to_numpy() for i in lhs])
    tab = [[int((mask & (y == 1)).sum()), int((mask & (y == 0)).sum())],
           [int((~mask & (y == 1)).sum()), int((~mask & (y == 0)).sum())]]
    mte = np.logical_and.reduce([Bte[i].to_numpy() if i in Bte else np.zeros(len(Bte), bool) for i in lhs])
    rules.append({"lhs": " & ".join(sorted(lhs)), "size": len(lhs), "support": sup, "confidence": conf,
                  "lift": conf / base, "added_value": conf - base, "leverage": sup - sa * base,
                  "fisher_p": stats.fisher_exact(tab, alternative="greater")[1],
                  "test_n": int(mte.sum()), "test_conf": float(yte[mte].mean()) if mte.sum() else np.nan,
                  "_set": lhs})
R = pd.DataFrame(rules)
R["p_bh"] = multipletests(R.fisher_p, method="fdr_bh")[1]
strong = R[(R.confidence >= .40) & (R.lift >= 1.5)].copy()
# drop a longer rule when a shorter subset is (almost) as confident
keep = [not any(o < s and c2 >= c - .02 for o, c2 in zip(strong._set, strong.confidence))
        for s, c in zip(strong._set, strong.confidence)]
pruned = strong[keep].sort_values(["lift", "support"], ascending=False).drop(columns="_set")
pruned.to_csv(TAB / "rules.csv", index=False)

# maximal and closed frequent itemsets
keys = list(freq)
by_len = {}
for k_ in keys:
    by_len.setdefault(len(k_), []).append(k_)
closed = maximal = 0
for k_ in keys:
    sups = [freq[s] for s in by_len.get(len(k_) + 1, []) if k_ < s]
    maximal += not sups
    closed += not any(np.isclose(v, freq[k_]) for v in sups)
res["apriori"] = {"items": B.shape[1], "frequent": len(freq), "closed": int(closed), "maximal": int(maximal),
                  "top10_rules_all": len(R), "strong": len(strong), "after_pruning": len(pruned),
                  "test_base": float(yte.mean()),
                  "pruned_test_conf_mean": float(pruned.test_conf.mean()),
                  "pruned_train_conf_mean": float(pruned.confidence.mean()),
                  "pruned_beat_base_on_test": int((pruned.test_conf > yte.mean()).sum()),
                  "sig_bh": int((pruned.p_bh < .05).sum())}

fig, ax = plt.subplots(figsize=(5.2, 3.6))
sc = ax.scatter(R.support, R.confidence, c=R.lift, s=9, cmap="viridis")
ax.axhline(base, color="grey", ls="--", lw=1)
ax.axhline(.4, color="#e4572e", ls=":", lw=1)
ax.set_xlabel("support")
ax.set_ylabel("confidence")
plt.colorbar(sc, label="lift")
plt.tight_layout()
plt.savefig(FIG / "rules.png", dpi=220)
plt.close()

save_json("cda.json", res)
print(json.dumps(res, indent=1, default=float))
for f in ["two_group", "k_group", "paired"]:
    print("\n##", f)
    print(pd.read_csv(TAB / f"{f}.csv").round(5).to_string(index=False))
print(pruned.head(15).round(3).to_string(index=False))
