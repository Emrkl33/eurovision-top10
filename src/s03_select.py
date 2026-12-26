"""Filter / wrapper / embedded selectors, shared by the selection stage and the in-fold models."""
import numpy as np
import pandas as pd
from sklearn.feature_selection import RFE, f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV

from common import SEED


def filter_sel(Zm, ym, k=12):
    F = f_classif(Zm, ym)[0]
    mi = mutual_info_classif(Zm, ym, random_state=SEED)
    rank = (pd.Series(F, Zm.columns).rank(ascending=False) + pd.Series(mi, Zm.columns).rank(ascending=False)) / 2
    return set(rank.nsmallest(k).index)


def wrapper_sel(Zm, ym, k=12):
    r = RFE(LogisticRegression(C=1.0, max_iter=3000), n_features_to_select=k).fit(Zm, ym)
    return set(Zm.columns[r.support_])


def embedded_sel(Zm, ym):
    m = LogisticRegressionCV(Cs=np.logspace(-2.2, 0, 15), l1_ratios=[1], solver="liblinear", cv=10,
                             scoring="neg_log_loss", max_iter=3000,
                             use_legacy_attributes=False).fit(Zm, ym)
    return set(Zm.columns[np.abs(m.coef_[0]) > 1e-8])


METHODS = {"Filter (F + MI)": filter_sel, "Wrapper (RFE)": wrapper_sel, "Embedded (Lasso)": embedded_sel}
def consensus(Zm, ym):
    """Columns picked by at least two of the three methods."""
    sets = [f(Zm, ym) for f in METHODS.values()]
    return [c for c in Zm.columns if sum(c in s for s in sets) >= 2]
