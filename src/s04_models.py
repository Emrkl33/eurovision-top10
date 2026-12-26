"""Logistic models: all / selected / PCA / UMAP / regularised / rebalanced; diagnostics; sensitivity."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import umap
from imblearn.over_sampling import RandomOverSampler, SMOTENC
from imblearn.under_sampling import RandomUnderSampler
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                             cohen_kappa_score, confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score, roc_auc_score, roc_curve)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, train_test_split
from statsmodels.stats.outliers_influence import variance_inflation_factor

from common import *
from s03_select import consensus

full, miss, tr, te = load()
X, y = xy(miss, tr)
Xte, yte = xy(miss, te)
y, yte = y.to_numpy(), yte.to_numpy()
RAW_NUM, ALL_NUM = NUM, NUM + ENGINEERED
CS = np.logspace(-3, 1, 17)


def prepare(Xa, Xb, ya, method="pmm"):
    """Impute and engineer, fitted on the first part only."""
    imp = ChainedImputer(method).fit(Xa)
    eng = Engineer()
    return eng.transform(imp.transform(Xa)), eng.transform(imp.transform(Xb))


def encode(Ea, Eb, num):
    enc = encoder(num).fit(Ea)
    cols = enc.get_feature_names_out()
    return (pd.DataFrame(enc.transform(Ea), columns=cols, index=Ea.index),
            pd.DataFrame(enc.transform(Eb), columns=cols, index=Eb.index))


def plain_lr(**kw):
    return LogisticRegression(C=np.inf, max_iter=5000, **kw)


def penalised(l1_ratios):
    return LogisticRegressionCV(Cs=CS, l1_ratios=l1_ratios, solver="saga", random_state=SEED, scoring="neg_log_loss",
                                cv=StratifiedKFold(5, shuffle=True, random_state=SEED), max_iter=4000,
                                use_legacy_attributes=False)


# ---------- model builders: (train, test, ytrain) -> (p_train, p_test) ----------
def m_original(Ea, Eb, ya):
    A, B = encode(Ea, Eb, RAW_NUM)
    m = plain_lr().fit(A, ya)
    return m.predict_proba(A)[:, 1], m.predict_proba(B)[:, 1]


def m_all(Ea, Eb, ya):
    A, B = encode(Ea, Eb, ALL_NUM)
    m = plain_lr().fit(A, ya)
    return m.predict_proba(A)[:, 1], m.predict_proba(B)[:, 1]


def m_selected(Ea, Eb, ya, clf=None):
    A, B = encode(Ea, Eb, ALL_NUM)
    cols = consensus(A, ya)
    m = (clf or plain_lr()).fit(A[cols], ya)
    return m.predict_proba(A[cols])[:, 1], m.predict_proba(B[cols])[:, 1]


def m_pca(Ea, Eb, ya):
    A, B = encode(Ea, Eb, ALL_NUM)
    cat = [c for c in A.columns if c not in ALL_NUM]
    pca = PCA(n_components=.80, svd_solver="full").fit(A[ALL_NUM])
    Za = np.column_stack([A[cat], pca.transform(A[ALL_NUM])])
    Zb = np.column_stack([B[cat], pca.transform(B[ALL_NUM])])
    m = plain_lr().fit(Za, ya)
    return m.predict_proba(Za)[:, 1], m.predict_proba(Zb)[:, 1]


def m_umap(Ea, Eb, ya):
    A, B = encode(Ea, Eb, ALL_NUM)
    cols = consensus(A, ya)
    um = umap.UMAP(n_neighbors=15, min_dist=0.0, random_state=SEED).fit(A[ALL_NUM])
    Za = np.column_stack([A[cols], um.embedding_])
    Zb = np.column_stack([B[cols], um.transform(B[ALL_NUM])])
    Zb = (Zb - Za.mean(0)) / Za.std(0)
    Za = (Za - Za.mean(0)) / Za.std(0)
    m = plain_lr().fit(Za, ya)
    return m.predict_proba(Za)[:, 1], m.predict_proba(Zb)[:, 1]


def m_pen(l1):
    def f(Ea, Eb, ya):
        A, B = encode(Ea, Eb, ALL_NUM)
        m = penalised(l1).fit(A, ya)
        return m.predict_proba(A)[:, 1], m.predict_proba(B)[:, 1]
    return f


MODELS = {"Logistic, original features": m_original, "Logistic, all + engineered": m_all,
          "Logistic, selected": m_selected, "Logistic, PCA (80 %)": m_pca,
          "Logistic, selected + UMAP": m_umap, "Ridge": m_pen([0]), "Lasso": m_pen([1]),
          "Elastic net": m_pen([.25, .5, .75])}


# ---------- imbalance strategies (applied to the training fold only) ----------
def rose(Ea, ya, rng):
    """Smoothed bootstrap (ROSE): balanced classes, Gaussian kernel around resampled seeds."""
    n = len(ya)
    newy = (rng.random(n) < .5).astype(int)
    out = []
    num = [c for c in Ea.columns if c not in CAT]
    d = len(num)
    pools = {k: Ea[ya == k] for k in (0, 1)}
    h = {k: (4 / ((d + 2) * len(v))) ** (1 / (d + 4)) * v[num].std().to_numpy() for k, v in pools.items()}
    for k in newy:
        row = pools[k].iloc[rng.integers(len(pools[k]))].copy()
        row[num] = row[num].to_numpy(float) + rng.normal(0, h[k])
        out.append(row)
    return pd.DataFrame(out).infer_objects(), newy


def resample(name, Ea, ya):
    if name == "Random over-sampling":
        return RandomOverSampler(random_state=SEED).fit_resample(Ea, ya)
    if name == "Random under-sampling":
        return RandomUnderSampler(random_state=SEED).fit_resample(Ea, ya)
    if name == "SMOTE-NC":
        return SMOTENC(categorical_features=CAT, random_state=SEED).fit_resample(Ea, ya)
    if name == "ROSE":
        return rose(Ea, ya, np.random.default_rng(SEED))
    return Ea, ya


STRATEGIES = ["None", "Cost-sensitive weights", "Random over-sampling", "Random under-sampling",
              "SMOTE-NC", "ROSE"]


def balanced_fit(strategy, kind, Ea, Eb, ya):
    """Selected-feature logistic ('selected') or ridge/all-features under one rebalancing strategy."""
    Es, ys = resample(strategy, Ea, ya)
    A, B = encode(Es, Eb, ALL_NUM)
    A0 = encode(Es, Ea, ALL_NUM)[1]
    weight = "balanced" if strategy == "Cost-sensitive weights" else None
    if kind == "selected":
        cols = consensus(*((encode(Ea, Eb, ALL_NUM)[0], ya)))       # selection on real rows
        m = plain_lr(class_weight=weight)
    elif kind == "lasso":
        cols = list(A.columns)
        m = LogisticRegression(C=LASSO_C, l1_ratio=1, solver="saga", random_state=SEED, class_weight=weight, max_iter=5000)
    else:
        cols = list(A.columns)
        m = LogisticRegression(C=RIDGE_C, class_weight=weight, max_iter=5000)
    m.fit(A[cols], ys)
    return m.predict_proba(A0[cols])[:, 1], m.predict_proba(B[cols])[:, 1]


# ---------- metrics ----------
def youden(yv, p):
    fpr, tpr, thr = roc_curve(yv, p)
    return float(thr[np.argmax(tpr - fpr)])


def metrics(yv, p, t=.5):
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(yv, pred, labels=[0, 1]).ravel()
    return {"auc": roc_auc_score(yv, p), "pr_auc": average_precision_score(yv, p),
            "brier": brier_score_loss(yv, p), "accuracy": (tp + tn) / len(yv),
            "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
            "precision": precision_score(yv, pred, zero_division=0), "f1": f1_score(yv, pred, zero_division=0),
            "kappa": cohen_kappa_score(yv, pred), "mcc": matthews_corrcoef(yv, pred),
            "bal_acc": balanced_accuracy_score(yv, pred)}


# ---------- cross-validation (imputation re-fitted in every fold) ----------
cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=5, random_state=SEED)
folds = []
for itr, iva in cv.split(X, y):
    Ea, Eb = prepare(X.iloc[itr], X.iloc[iva], y[itr])
    folds.append((Ea, Eb, y[itr], y[iva]))
print("folds prepared", flush=True)
Etr, Ete = prepare(X, Xte, y)


def evaluate(fun):
    rows_05, rows_t = [], []
    for Ea, Eb, ya, yv in folds:
        ptr, pv = fun(Ea, Eb, ya)
        rows_05.append(metrics(yv, pv))
        rows_t.append(metrics(yv, pv, youden(ya, ptr)))
    ptr, pte = fun(Etr, Ete, y)
    oof = np.zeros(len(y))                                    # threshold from out-of-fold predictions
    for (Ea, Eb, ya, yv), (_, iva) in zip(folds[:10], list(cv.split(X, y))[:10]):
        oof[iva] = fun(Ea, Eb, ya)[1]
    t = youden(y, oof)
    a, b = pd.DataFrame(rows_05), pd.DataFrame(rows_t)
    return {"cv": a.mean().to_dict(), "cv_sd": a.std().to_dict(), "cv_t": b.mean().to_dict(),
            "test": metrics(yte, pte), "test_t": metrics(yte, pte, t), "threshold": t,
            "train_auc": roc_auc_score(y, ptr)}, pte


results, preds = {}, {}
for name, fun in MODELS.items():
    results[name], preds[name] = evaluate(fun)
    r = results[name]
    print(f"{name:32s} cvAUC={r['cv']['auc']:.3f} testAUC={r['test']['auc']:.3f} train={r['train_auc']:.3f}", flush=True)

# tuned penalties on the full training set
A, B = encode(Etr, Ete, ALL_NUM)
tuned, coefs = {}, {}
for name, l1 in [("Ridge", [0]), ("Lasso", [1]), ("Elastic net", [.25, .5, .75])]:
    m = penalised(l1).fit(A, y)
    tuned[name] = {"C": float(np.ravel(m.C_)[0]), "l1_ratio": float(np.ravel(m.l1_ratio_)[0]),
                   "nonzero": int((np.abs(m.coef_[0]) > 1e-6).sum())}
    coefs[name] = m.coef_[0]
RIDGE_C, LASSO_C = tuned["Ridge"]["C"], tuned["Lasso"]["C"]
pd.DataFrame(coefs, index=A.columns).to_csv(TAB / "penalised_coefs.csv")

# ---------- balanced vs imbalanced ----------
balance, bal_preds = {}, {}
for kind, label in [("selected", "Selected logistic"), ("ridge", "Ridge"), ("lasso", "Lasso")]:
    for s in STRATEGIES:
        r, p = evaluate(lambda Ea, Eb, ya, s=s, kind=kind: balanced_fit(s, kind, Ea, Eb, ya))
        balance[f"{label} | {s}"] = r
        bal_preds[f"{label} | {s}"] = p
        print(f"{label} | {s}: cvAUC={r['cv']['auc']:.3f} sens={r['cv']['sensitivity']:.3f} "
              f"spec={r['cv']['specificity']:.3f}", flush=True)

# ---------- bootstrap intervals for test AUC ----------
rng = np.random.default_rng(SEED)
boot = [rng.integers(0, len(yte), len(yte)) for _ in range(2000)]
boot = [b for b in boot if 0 < yte[b].sum() < len(b)]
for name, p in preds.items():
    results[name]["test_auc_ci"] = np.percentile([roc_auc_score(yte[b], p[b]) for b in boot], [2.5, 97.5]).tolist()

save_json("models.json", {"models": results, "balance": balance, "tuned": tuned})

# ---------- diagnostics of the selected-feature model ----------
sel = consensus(A, y)
Xs = sm.add_constant(A[sel])
logit = sm.Logit(y, Xs).fit(disp=0)
groups = pd.factorize(full.loc[tr, "country"])[0]
robust = sm.Logit(y, Xs).fit(disp=0, cov_type="cluster", cov_kwds={"groups": groups})
ci = robust.conf_int()
coef = pd.DataFrame({"beta": logit.params, "se": logit.bse, "se_cluster": robust.bse, "p": logit.pvalues,
                     "p_cluster": robust.pvalues, "or": np.exp(logit.params), "lo": np.exp(ci[0]),
                     "hi": np.exp(ci[1])})
coef["vif"] = [np.nan] + [variance_inflation_factor(Xs.to_numpy(float), i) for i in range(1, Xs.shape[1])]
coef.to_csv(TAB / "coefficients.csv")

raw_vals = Etr
box = {}
for c in [s for s in sel if s in ALL_NUM]:
    x = raw_vals[c] - raw_vals[c].min()
    x = x + x[x > 0].min() / 2
    t = x * np.log(x)
    m = sm.Logit(y, Xs.assign(bt=(t - t.mean()) / t.std())).fit(disp=0)
    box[c] = float(m.pvalues["bt"])

p_hat = logit.predict(Xs)
dec = pd.qcut(p_hat, 10, labels=False, duplicates="drop")
hl = sum((y[dec == g].sum() - p_hat[dec == g].sum()) ** 2 /
         (p_hat[dec == g].sum() * (1 - p_hat[dec == g].mean())) for g in np.unique(dec))
infl = logit.get_influence()
cooks = infl.cooks_distance[0]
keep = cooks <= 4 / len(y)
refit = sm.Logit(y[keep], Xs[keep]).fit(disp=0)
Aall = sm.add_constant(A)
vif_all = {c: float(variance_inflation_factor(Aall.to_numpy(float), i))
           for i, c in enumerate(Aall.columns) if c != "const"}
diag = {"features": sel, "mcfadden": float(logit.prsquared), "llr": float(logit.llr),
        "llr_p": float(logit.llr_pvalue), "aic": float(logit.aic),
        "hosmer_lemeshow": float(hl), "hl_p": float(stats.chi2.sf(hl, len(np.unique(dec)) - 2)),
        "box_tidwell_p": box, "max_vif_selected": float(coef.vif.max()),
        "vif_all_infinite": int(sum(v > 1e6 for v in vif_all.values())),
        "vif_all_over_10": int(sum(v > 10 for v in vif_all.values())),
        "cooks_over_4n": int((~keep).sum()), "cooks_max": float(cooks.max()),
        "max_sign_flips_without_influential": int((np.sign(refit.params) != np.sign(logit.params)).sum()),
        "refit_params": refit.params.to_dict(), "intercept": float(logit.params["const"])}

# ---------- sensitivity analyses ----------
sens = {}


def cv_test(Xa, ya, Xb, yb, extra=None, method="pmm"):
    aucs = []
    for itr, iva in RepeatedStratifiedKFold(n_splits=10, n_repeats=2, random_state=SEED).split(Xa, ya):
        Ea, Eb = prepare(Xa.iloc[itr], Xa.iloc[iva], ya[itr], method)
        A_, B_ = encode(Ea, Eb, ALL_NUM)
        if extra is not None:
            mu, sd = extra.loc[Ea.index].mean(), extra.loc[Ea.index].std()
            A_ = A_.join((extra.loc[Ea.index] - mu) / sd)
            B_ = B_.join((extra.loc[Eb.index] - mu) / sd)
        m = LogisticRegression(C=RIDGE_C, max_iter=5000).fit(A_, ya[itr])
        aucs.append(roc_auc_score(ya[iva], m.predict_proba(B_)[:, 1]))
    Ea, Eb = prepare(Xa, Xb, ya, method)
    A_, B_ = encode(Ea, Eb, ALL_NUM)
    if extra is not None:
        mu, sd = extra.loc[Ea.index].mean(), extra.loc[Ea.index].std()
        A_ = A_.join((extra.loc[Ea.index] - mu) / sd)
        B_ = B_.join((extra.loc[Eb.index] - mu) / sd)
    m = LogisticRegression(C=RIDGE_C, max_iter=5000).fit(A_, ya)
    return {"cv_auc": float(np.mean(aucs)), "test_auc": float(roc_auc_score(yb, m.predict_proba(B_)[:, 1]))}


sens["Main ridge model (PMM)"] = cv_test(X, y, Xte, yte)
sens["Median/mode imputation"] = cv_test(X, y, Xte, yte, method="simple")
sens["Complete data (no gaps created)"] = cv_test(*[v for v in (full.loc[tr, CAT + NUM], y, full.loc[te, CAT + NUM], yte)])
sens["+ post-contest YouTube metrics"] = cv_test(X, y, Xte, yte, extra=full[["yt_log_views", "yt_log_likes"]])
past, future = full.index[full.year <= 2021], full.index[full.year > 2021]
sens["Temporal split (train 2008-21, test 2022-24)"] = cv_test(
    miss.loc[past, CAT + NUM], full.loc[past, TARGET].to_numpy(),
    miss.loc[future, CAT + NUM], full.loc[future, TARGET].to_numpy())
aucs = []
for s in range(30):
    a, b = train_test_split(full.index, test_size=.25, stratify=full[TARGET], random_state=s)
    Ea, Eb = prepare(miss.loc[a, CAT + NUM], miss.loc[b, CAT + NUM], None)
    A_, B_ = encode(Ea, Eb, ALL_NUM)
    m = LogisticRegression(C=RIDGE_C, max_iter=5000).fit(A_, full.loc[a, TARGET])
    aucs.append(roc_auc_score(full.loc[b, TARGET], m.predict_proba(B_)[:, 1]))
sens["30 random splits"] = {"mean": float(np.mean(aucs)), "min": float(min(aucs)), "max": float(max(aucs))}
save_json("diagnostics.json", {"diagnostics": diag, "sensitivity": sens})

# ---------- figures ----------
FINAL = "Lasso"
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for name in ["Logistic, original features", "Logistic, all + engineered", "Logistic, selected", "Ridge", "Lasso",
             "Elastic net"]:
    fpr, tpr, _ = roc_curve(yte, preds[name])
    axes[0].plot(fpr, tpr, lw=1.4, label=f"{name.replace('Logistic, ', '')} ({results[name]['test']['auc']:.3f})")
axes[0].plot([0, 1], [0, 1], "k:", lw=1)
axes[0].set_xlabel("1 - specificity")
axes[0].set_ylabel("sensitivity")
axes[0].legend(fontsize=8, title="test AUC", loc="lower right")
thr = np.linspace(.05, .7, 66)
p = preds[FINAL]
for key, lab in [("sensitivity", "sensitivity"), ("specificity", "specificity"), ("f1", "F1"), ("kappa", "kappa")]:
    axes[1].plot(thr, [metrics(yte, p, t)[key] for t in thr], label=lab)
axes[1].axvline(results[FINAL]["threshold"], color="grey", ls="--", lw=1)
axes[1].set_xlabel("probability threshold (Lasso, test set)")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG / "roc.png", dpi=220)
plt.close()

c = coef.drop(index="const").sort_values("or")
fig, ax = plt.subplots(figsize=(5.6, 3.4))
ax.errorbar(c["or"], range(len(c)), xerr=[c["or"] - c.lo, c.hi - c["or"]], fmt="o", color="#1f3b57", capsize=3)
ax.set_yticks(range(len(c)))
ax.set_yticklabels(c.index)
ax.axvline(1, color="#e4572e", ls="--", lw=1)
ax.set_xscale("log")
ax.set_xticks([.6, .8, 1, 1.25, 1.6, 2])
ax.set_xticklabels(["0.6", "0.8", "1", "1.25", "1.6", "2"])
ax.minorticks_off()
ax.set_xlabel("odds ratio per standard deviation (95 % CI, clustered by country)")
plt.tight_layout()
plt.savefig(FIG / "coef.png", dpi=220)
plt.close()

fig, axes = plt.subplots(1, 3, figsize=(10, 3))
stats.probplot(infl.resid_studentized, dist="norm", plot=axes[0])
axes[0].set_title("Studentised residuals", fontsize=11)
axes[1].scatter(range(len(y)), cooks, s=6)
axes[1].axhline(4 / len(y), color="#e4572e", ls="--", lw=1)
axes[1].set_title("Cook's distance", fontsize=11)
cal = pd.DataFrame({"p": p_hat, "y": y, "d": dec}).groupby("d")[["p", "y"]].mean()
axes[2].plot(cal.p, cal.y, "o-")
axes[2].plot([0, cal.p.max()], [0, cal.p.max()], "k:")
axes[2].set_title("Calibration by decile", fontsize=11)
plt.tight_layout()
plt.savefig(FIG / "diag.png", dpi=220)
plt.close()

print(json.dumps({"tuned": tuned, "diag": diag, "sens": sens}, indent=1, default=float))
for block in (results, balance):
    t = pd.DataFrame({k: {**{f"cv_{m}": v["cv"][m] for m in ["auc", "sensitivity", "specificity", "f1", "kappa", "brier"]},
                          "test_auc": v["test"]["auc"], "test_sens_t": v["test_t"]["sensitivity"],
                          "test_spec_t": v["test_t"]["specificity"], "test_f1_t": v["test_t"]["f1"],
                          "thr": v["threshold"]} for k, v in block.items()}).T
    print(t.round(3).to_string())
print(coef.round(3).to_string())
