"""Feature engineering, filter / wrapper / embedded selection with stability, PCA, t-SNE, UMAP."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import umap
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import silhouette_score

from common import *
from s03_select import METHODS

sns.set_theme(style="whitegrid", font="Times New Roman")
full, miss, tr, te = load()
X, y = xy(miss, tr)
imp = ChainedImputer("pmm").fit(X)
E = Engineer().fit_transform(imp.transform(X))
num_cols = NUM + ENGINEERED
enc = encoder(num_cols).fit(E)
Z = pd.DataFrame(enc.transform(E), columns=enc.get_feature_names_out(), index=E.index)
res = {"n_encoded": Z.shape[1], "events_per_variable": float(y.sum() / Z.shape[1])}

# ---------- EDA on created features ----------
rows = []
for c in ENGINEERED:
    a, b = E.loc[y == 1, c], E.loc[y == 0, c]
    rows.append({"feature": c, "median_top": a.median(), "median_rest": b.median(),
                 "p": stats.mannwhitneyu(a, b).pvalue, "skew": E[c].skew()})
pd.DataFrame(rows).to_csv(TAB / "engineered.csv", index=False)
fig, axes = plt.subplots(1, 5, figsize=(10, 2.8))
for ax, c in zip(axes, ENGINEERED):
    sns.violinplot(data=E.assign(y=y), x="y", y=c, ax=ax, color="#d9e6f2", cut=0, linewidth=.9)
    ax.set_xlabel("Top-10")
    ax.set_ylabel("")
    ax.set_title(c, fontsize=11)
plt.tight_layout()
plt.savefig(FIG / "engineered.png", dpi=220)
plt.close()

before = E[SKEWED].skew()
after = Z[SKEWED].skew()
pd.DataFrame({"skew_before": before, "skew_after": after}).to_csv(TAB / "skew.csv")


# ---------- feature selection ----------
chosen = {name: f(Z, y) for name, f in METHODS.items()}
votes = pd.Series({c: sum(c in s for s in chosen.values()) for c in Z.columns})
final = [c for c in Z.columns if votes[c] >= 2]
pd.DataFrame({n: [int(c in s) for c in Z.columns] for n, s in chosen.items()},
             index=Z.columns).assign(votes=votes).sort_values("votes", ascending=False).to_csv(TAB / "selection.csv")
res["selected"] = {n: sorted(s) for n, s in chosen.items()}
res["consensus"] = final

# stability over 50 bootstrap resamples (Nogueira index and mean pairwise Jaccard)
rng = np.random.default_rng(SEED)
M = {n: [] for n in METHODS}
for b in range(50):
    idx = rng.integers(0, len(Z), len(Z))
    for n, f in METHODS.items():
        s = f(Z.iloc[idx], y.iloc[idx])
        M[n].append([c in s for c in Z.columns])
stab = []
for n, m in M.items():
    m = np.array(m, float)
    B_, d = m.shape
    pf = m.mean(0)
    kbar = m.sum(1).mean()
    nog = 1 - (B_ / (B_ - 1) * pf * (1 - pf)).mean() / ((kbar / d) * (1 - kbar / d))
    jac = np.mean([(m[i] * m[j]).sum() / max((m[i] + m[j] > 0).sum(), 1)
                   for i in range(B_) for j in range(i + 1, B_)])
    stab.append({"method": n, "n_selected": len(chosen[n]), "mean_size": kbar, "nogueira": nog, "jaccard": jac,
                 "stable_features": ", ".join(Z.columns[pf >= .8])})
pd.DataFrame(stab).to_csv(TAB / "stability.csv", index=False)

# ---------- dimension reduction on the numeric block ----------
N = Z[[c for c in num_cols]]
pca = PCA().fit(N)
cum = np.cumsum(pca.explained_variance_ratio_)
P = pca.transform(N)
res["pca"] = {"var_pc1_2": float(cum[1]), "n_kaiser": int((pca.explained_variance_ > 1).sum()),
              "n80": int(np.searchsorted(cum, .80) + 1), "n90": int(np.searchsorted(cum, .90) + 1),
              "p": N.shape[1]}
load_ = pd.DataFrame(pca.components_[:4].T, index=N.columns, columns=["PC1", "PC2", "PC3", "PC4"])
load_.to_csv(TAB / "loadings.csv")
res["pca"]["top_loadings"] = {c: load_[c].abs().nlargest(5).index.tolist() for c in load_}

grid = []
tsne_emb, um_emb = {}, {}
for perp in [5, 15, 30, 50]:
    emb = TSNE(perplexity=perp, random_state=SEED, init="pca").fit_transform(N)
    tsne_emb[perp] = emb
    grid.append({"method": "t-SNE", "setting": f"perplexity={perp}", "trust": trustworthiness(N, emb, n_neighbors=10),
                 "sil_top10": silhouette_score(emb, y), "sil_semi": silhouette_score(emb, E.semi_final)})
for nn in [5, 15, 50]:
    for md in [0.0, 0.1, 0.5]:
        emb = umap.UMAP(n_neighbors=nn, min_dist=md, random_state=SEED).fit_transform(N)
        um_emb[(nn, md)] = emb
        grid.append({"method": "UMAP", "setting": f"n_neighbors={nn}, min_dist={md}",
                     "trust": trustworthiness(N, emb, n_neighbors=10),
                     "sil_top10": silhouette_score(emb, y), "sil_semi": silhouette_score(emb, E.semi_final)})
grid.append({"method": "PCA", "setting": "2 components", "trust": trustworthiness(N, P[:, :2], n_neighbors=10),
             "sil_top10": silhouette_score(P[:, :2], y), "sil_semi": silhouette_score(P[:, :2], E.semi_final)})
G = pd.DataFrame(grid)
G.to_csv(TAB / "dr_grid.csv", index=False)
best_t = max(tsne_emb, key=lambda k: trustworthiness(N, tsne_emb[k], n_neighbors=10))
best_u = max(um_emb, key=lambda k: trustworthiness(N, um_emb[k], n_neighbors=10))
res["best_tsne"], res["best_umap"] = best_t, list(best_u)

fig, axes = plt.subplots(1, 4, figsize=(10.4, 2.8))
axes[0].plot(range(1, len(cum) + 1), pca.explained_variance_ratio_ * 100, marker="o", ms=3)
axes[0].set_title("PCA scree (%)", fontsize=11)
axes[0].set_xlabel("component")
for ax, emb, title in [(axes[1], P[:, :2], "PCA"), (axes[2], tsne_emb[best_t], f"t-SNE (perp. {best_t})"),
                       (axes[3], um_emb[best_u], f"UMAP ({best_u[0]}, {best_u[1]})")]:
    for cls, col, lab in [(0, "#b8c4d0", "other"), (1, "#e4572e", "Top-10")]:
        ax.scatter(*emb[y.to_numpy() == cls].T, s=6, c=col, label=lab, alpha=.85)
    ax.set_title(title, fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG / "dr.png", dpi=220)
plt.close()

save_json("features.json", res)
print(json.dumps(res, indent=1, default=float))
for f in ["engineered", "selection", "stability", "dr_grid", "skew"]:
    print("\n##", f)
    print(pd.read_csv(TAB / f"{f}.csv").round(3).to_string(index=False))
