"""Report figures, drawn at print size so that labels stay readable.  python report/figures.py"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib.lines import Line2D
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import cohen_kappa_score, f1_score, roc_auc_score, roc_curve

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from common import *  # noqa: E402,F403

FIGS = HERE / "figures"
BLUE, ORANGE, GREEN, INK, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#222222", "#8a8a8a"
W, C = 7.0, 3.38
plt.rcParams.update({
    "font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9.5,
    "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "axes.edgecolor": "#666666",
    "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "legend.frameon": False, "savefig.dpi": 300, "axes.labelpad": 2, "axes.titlepad": 4})
LAB = {"ly_final_vote": "Prior final vote share", "ly_final_recip": "Prior final reciprocity",
       "ly_sf_vote": "Prior semi vote share", "ly_sf_recip": "Prior semi reciprocity", "loudness": "Loudness (LUFS)",
       "danceability": "Danceability", "total_words": "Total words", "spectral_energy": "Spectral energy",
       "joy": "Joy score", "length_s": "Track length (s)", "type_token_ratio": "Type-token ratio",
       "compression_ratio": "Compression ratio", "anger": "Anger", "fear": "Fear", "dissonance": "Dissonance",
       "spectral_centroid": "Spectral centroid", "onset_rate": "Onset rate", "bpm": "Tempo (BPM)",
       "dynamic_complexity": "Dynamic complexity", "chords_strength": "Chord strength", "topic": "Topic",
       "vote_x_recip": "Vote share × reciprocity", "vote_strength": "Mean vote share", "valence": "Valence",
       "words_per_s": "Words per second", "energy_dance": "Energy × danceability"}
rng = np.random.default_rng(SEED)


def save(fig, name, **kw):
    fig.tight_layout(pad=.3, **kw)
    fig.savefig(FIGS / f"{name}.png")
    plt.close(fig)


def class_legend(ax, **kw):
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=4.5, color=BLUE, label="Other"),
                       Line2D([], [], marker="o", ls="", ms=4.5, color=ORANGE, label="Top ten")],
              handletextpad=.1, **kw)


full, miss, tr, te = load()
Tr = miss.loc[tr]
X, y = xy(miss, tr)
Xte, yte = xy(miss, te)
yv, ytv = y.to_numpy(), yte.to_numpy()
imp = ChainedImputer("pmm").fit(X)
Xi, Xti = imp.transform(X), imp.transform(Xte)
E, Et = Engineer().transform(Xi), Engineer().transform(Xti)
ALL = NUM + ENGINEERED

# 1 histograms
fig, axes = plt.subplots(2, 4, figsize=(W, 2.45))
for ax, c in zip(axes.flat, ["ly_final_vote", "ly_sf_vote", "length_s", "loudness", "danceability",
                             "spectral_energy", "total_words", "joy"]):
    ax.hist(Tr[c].dropna(), bins=24, color=BLUE, edgecolor="white", linewidth=.4)
    ax.set_xlabel(LAB[c])
for ax in axes[:, 0]:
    ax.set_ylabel("Entries")
save(fig, "hist", h_pad=.6)


# 2 box plots with jitter
def boxes(axes, frame, cols):
    for ax, c in zip(axes, cols):
        for k, col in [(0, BLUE), (1, ORANGE)]:
            v = frame.loc[y == k, c].dropna()
            ax.scatter(k + rng.uniform(-.27, .27, len(v)), v, s=2.2, color=col, alpha=.45, lw=0)
            ax.boxplot(v, positions=[k], widths=.6, showfliers=False, medianprops={"color": INK, "lw": 1.5},
                       boxprops={"lw": .8}, whiskerprops={"lw": .8}, capprops={"lw": .8})
        ax.set_xticks([0, 1], ["Other", "Top ten"])
        ax.set_title(LAB[c])


fig, axes = plt.subplots(1, 5, figsize=(W, 1.75))
boxes(axes, Tr, ["ly_final_vote", "ly_final_recip", "danceability", "dynamic_complexity", "joy"])
save(fig, "box", w_pad=.5)

# 3 correlation heat map + scatter plots
cv_ = ["ly_final_vote", "ly_final_recip", "ly_sf_vote", "ly_sf_recip", "total_words", "type_token_ratio",
       "compression_ratio", "dissonance", "spectral_centroid", "danceability", "onset_rate"]
R = Tr[cv_].corr(method="spearman").to_numpy()
fig = plt.figure(figsize=(W, 2.95))
gs = fig.add_gridspec(2, 2, width_ratios=[1.75, 1])
ax = fig.add_subplot(gs[:, 0])
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("d", [BLUE, "#f0efec", "#d6453d"])
ax.imshow(np.ma.masked_where(np.triu(np.ones_like(R, bool)), R)[1:, :-1], cmap=cmap, vmin=-1, vmax=1, aspect="auto")
for i in range(1, len(cv_)):
    for j in range(i):
        ax.text(j, i - 1, f"{R[i, j]:.2f}".replace("0.", ".").replace("-", "−"), ha="center", va="center", fontsize=7.5,
                color="white" if abs(R[i, j]) > .6 else INK)
ax.set_yticks(range(len(cv_) - 1), [LAB[c] for c in cv_[1:]])
ax.set_xticks(range(len(cv_) - 1), [LAB[c] for c in cv_[:-1]], rotation=32, ha="right", rotation_mode="anchor", fontsize=8)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
for k, (a, b) in enumerate([("ly_final_vote", "ly_final_recip"), ("total_words", "compression_ratio")]):
    ax = fig.add_subplot(gs[k, 1])
    for cls, col in [(0, BLUE), (1, ORANGE)]:
        ax.scatter(Tr.loc[y == cls, a], Tr.loc[y == cls, b], s=5, color=col, alpha=.6, lw=0)
    ax.set_xlabel(LAB[a])
    ax.set_ylabel(LAB[b].replace("Prior final r", "R"))
    if k == 0:
        class_legend(ax, loc="lower right", borderpad=0, labelspacing=.1)
save(fig, "corr")

# 4 mosaic plots (tile width = share of entries)
fig, axes = plt.subplots(1, 2, figsize=(C, 1.75), sharey=True, gridspec_kw={"width_ratios": [1, 1.3]})
for ax, c, short in [(axes[0], "semi_final", {"Auto": "Auto", "SF1": "SF1", "SF2": "SF2"}),
                     (axes[1], "region", {"Balkan": "Balk.", "Eastern": "East.", "Mediterranean": "Med.",
                                          "Nordic-Baltic": "Nord.", "Western": "West."})]:
    x0 = 0
    for lv, lab in short.items():
        m = Tr[c] == lv
        w, p = m.mean(), y[m].mean()
        ax.bar(x0, p, w - .012, align="edge", color=ORANGE)
        ax.bar(x0, 1 - p - .012, w - .012, bottom=p + .012, align="edge", color="#cfe0f5")
        ax.text(x0 + w / 2 + (.02 if lv == "Auto" else 0), p + .04, f"{100 * p:.0f}%", ha="center", fontsize=7.5)
        ax.text(x0 + w / 2, -.04, lab, ha="center", va="top", fontsize=8)
        x0 += w
    ax.set_xticks([])
    ax.set_xlim(0, 1)
    ax.set_title("Semi-final" if c == "semi_final" else "Region")
    ax.spines["bottom"].set_visible(False)
axes[0].set_ylabel("Share within group")
save(fig, "mosaic")

# 5 missingness
fig, axes = plt.subplots(1, 2, figsize=(W, 1.95), gridspec_kw={"width_ratios": [1.45, 1]})
S = Tr.sort_values("year")
ax = axes[0]
ax.imshow(S[MISSING_VARS].isna().T, aspect="auto", interpolation="nearest",
          cmap=matplotlib.colors.ListedColormap(["#ecebe7", "#174a86"]))
ax.set_yticks(range(len(MISSING_VARS)), [LAB[c].split(" (")[0] for c in MISSING_VARS], fontsize=7.5)
yrs = S.year.to_numpy()
ticks = [2008, 2011, 2014, 2017, 2021, 2024]
ax.set_xticks([np.searchsorted(yrs, t) for t in ticks], ticks)
ax.axhline(len(MAR_VARS) - .5, color=ORANGE, lw=1.2)
ax.set_xlabel("Training entries, ordered by contest year")
by = pd.DataFrame({"a": Tr[list(MAR_VARS)].isna().mean(axis=1), "b": Tr[list(MCAR_VARS)].isna().mean(axis=1),
                   "year": Tr.year}).groupby("year").mean() * 100
axes[1].plot(by.index, by.a, "-o", color=BLUE, ms=3.5, lw=1.6, label="8 audio variables")
axes[1].plot(by.index, by.b, "--s", color=ORANGE, ms=3.2, lw=1.6, label="6 lyric, chord, topic variables")
axes[1].set_xlabel("Contest year")
axes[1].set_ylabel("Missing cells (%)")
axes[1].set_ylim(0)
axes[1].legend(loc="upper right")
save(fig, "missing", w_pad=1.2)

# 6 densities before / after imputation
med = ChainedImputer("simple").fit(X).transform(X)
fig, axes = plt.subplots(1, 5, figsize=(W, 1.5))
for ax, c in zip(axes, ["loudness", "danceability", "bpm", "total_words", "joy"]):
    g = np.linspace(X[c].min(), X[c].max(), 250)
    for v, col, ls, lw in [(med[c], GREY, ":", 1.4), (X[c].dropna(), BLUE, "-", 2.2), (Xi[c], ORANGE, "--", 1.4)]:
        ax.plot(g, stats.gaussian_kde(v)(g), color=col, ls=ls, lw=lw)
    ax.set_yticks([])
    ax.set_xlabel(LAB[c])
fig.legend(handles=[Line2D([], [], color=BLUE, lw=2.2, label="Observed"),
                    Line2D([], [], color=ORANGE, ls="--", lw=1.4, label="After PMM"),
                    Line2D([], [], color=GREY, ls=":", lw=1.4, label="After median fill")],
           loc="upper center", ncol=3, borderpad=0)
save(fig, "impute", rect=(0, 0, 1, .89))

# 7 engineered features
fig, axes = plt.subplots(1, 3, figsize=(C, 1.7))
boxes(axes, E, ["vote_x_recip", "vote_strength", "valence"])
axes[0].set_title("Share × recip.")
save(fig, "engineered", w_pad=.4)

# 8 dimension reduction
import umap  # noqa: E402
enc = encoder(ALL).fit(E)
Z = pd.DataFrame(enc.transform(E), columns=enc.get_feature_names_out(), index=E.index)
N = Z[ALL]
pca = PCA().fit(N)
P = pca.transform(N)
fig, axes = plt.subplots(1, 4, figsize=(W, 1.8))
cum = np.cumsum(pca.explained_variance_ratio_) * 100
axes[0].plot(range(1, 30), cum, "-o", color=BLUE, ms=2.5, lw=1.5)
axes[0].axhline(80, color=GREY, ls="--", lw=.8)
axes[0].text(29, 73, "80%", ha="right", fontsize=8.5)
axes[0].set_xlabel("Number of components")
axes[0].set_title("PCA: cumulative variance (%)")
for ax, emb, t in [(axes[1], P[:, :2], "PCA, first two PCs"),
                   (axes[2], TSNE(perplexity=30, random_state=SEED, init="pca").fit_transform(N), "t-SNE, perplexity 30"),
                   (axes[3], umap.UMAP(n_neighbors=15, min_dist=0., random_state=SEED).fit_transform(N), "UMAP, 15 neighbours")]:
    for cls, col in [(0, BLUE), (1, ORANGE)]:
        ax.scatter(*emb[yv == cls].T, s=5, color=col, alpha=.65, lw=0)
    ax.set_title(t)
    ax.set_xticks([])
    ax.set_yticks([])
class_legend(axes[3], loc="upper left", borderpad=0, labelspacing=.1)
save(fig, "dr", w_pad=.4)

# 9 ROC, thresholds
M = json.loads((OUT / "models.json").read_text(encoding="utf-8"))["models"]
A, B = Z, pd.DataFrame(enc.transform(Et), columns=Z.columns, index=Et.index)
e0 = encoder(NUM).fit(E)
p_all = LogisticRegression(C=np.inf, max_iter=5000).fit(e0.transform(E), yv).predict_proba(e0.transform(Et))[:, 1]
las = LogisticRegression(C=.1, l1_ratio=1, solver="saga", max_iter=5000, random_state=SEED).fit(A, yv)
rid = LogisticRegression(C=.01, max_iter=5000).fit(A, yv)
p_l, p_r = las.predict_proba(B)[:, 1], rid.predict_proba(B)[:, 1]
for p, k in [(p_all, "Logistic, original features"), (p_l, "Lasso"), (p_r, "Ridge")]:   # must equal the pipeline
    assert abs(roc_auc_score(ytv, p) - M[k]["test"]["auc"]) < .002, (k, roc_auc_score(ytv, p))
fig, axes = plt.subplots(1, 2, figsize=(C, 1.95))
for p, col, ls, lab in [(p_all, GREEN, ":", "Unpenalised"), (p_r, ORANGE, "--", "Ridge"), (p_l, BLUE, "-", "Lasso")]:
    f, t, _ = roc_curve(ytv, p)
    axes[0].plot(f, t, color=col, ls=ls, lw=1.6, label=lab)
axes[0].plot([0, 1], [0, 1], color=GREY, lw=.7)
axes[0].set_xlabel("1 − specificity")
axes[0].set_ylabel("Sensitivity")
axes[0].legend(loc="lower right", fontsize=8, borderpad=0, labelspacing=.1, handlelength=1.5, borderaxespad=.1)
thr = np.linspace(.08, .5, 85)
q = np.array([[(p_l[ytv == 1] >= t).mean(), (p_l[ytv == 0] < t).mean(), cohen_kappa_score(ytv, p_l >= t)] for t in thr])
for j, (col, ls, lab) in enumerate([(BLUE, "-", "Sensitivity"), (ORANGE, "--", "Specificity"), (GREEN, ":", "Kappa")]):
    axes[1].plot(thr, q[:, j], color=col, ls=ls, lw=1.6, label=lab)
axes[1].axvline(M["Lasso"]["threshold"], color=GREY, lw=.8)
axes[1].set_xlabel("Lasso threshold")
axes[1].set_ylabel("Metric value", labelpad=1)
axes[1].set_ylim(-.05, 1.42)
axes[1].set_yticks([0, .5, 1])
axes[1].legend(loc="upper right", fontsize=8, borderpad=0, labelspacing=.1, handlelength=1.5, borderaxespad=0)
save(fig, "roc", w_pad=.6)

# 10 diagnostics
sel = json.loads((OUT / "features.json").read_text(encoding="utf-8"))["consensus"]
Xs = sm.add_constant(A[sel])
fit = sm.Logit(yv, Xs).fit(disp=0)
ph, cook = fit.predict(Xs).to_numpy(), fit.get_influence().cooks_distance[0]
fig, axes = plt.subplots(1, 4, figsize=(W, 1.75))
for ax, c in zip(axes, ["length_s", "ly_final_recip"]):
    pos = E[c] > 0                                   # entries with a true zero form their own group
    g = pd.qcut(E[c].where(pos), 6 if (~pos).any() else 8, labels=False).fillna(-1)
    t = pd.DataFrame({"x": E[c], "y": yv}).groupby(g).agg(x=("x", "mean"), s=("y", "sum"), n=("y", "size"))
    ax.plot(t.x, np.log((t.s + .5) / (t.n - t.s + .5)), "o", color=BLUE, ms=4.5)
    b = np.polyfit(t.x, np.log((t.s + .5) / (t.n - t.s + .5)), 1)
    ax.plot(t.x, np.polyval(b, t.x), color=GREY, lw=1)
    ax.set_xlabel(LAB[c])
    ax.set_title("Empirical log-odds")
axes[2].scatter(range(len(yv)), cook, s=4, color=BLUE, lw=0)
axes[2].axhline(4 / len(yv), color=ORANGE, ls="--", lw=1)
axes[2].set_title("Cook's distance")
axes[2].set_xlabel("Training entry")
d = pd.qcut(ph, 10, labels=False)
cal = pd.DataFrame({"p": ph, "y": yv}).groupby(d).mean()
axes[3].plot([0, .6], [0, .6], color=GREY, lw=.8)
axes[3].plot(cal.p, cal.y, "-o", color=BLUE, ms=4, lw=1.4)
axes[3].set_title("Calibration by decile")
axes[3].set_xlabel("Mean predicted probability")
axes[3].set_ylabel("Observed share")
save(fig, "diag", w_pad=.4)
print("figures done; McFadden", round(fit.prsquared, 4))
