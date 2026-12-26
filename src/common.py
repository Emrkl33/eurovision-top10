"""Shared configuration, data preparation and leakage-safe transformers."""
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import BayesianRidge, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, PowerTransformer, StandardScaler

warnings.filterwarnings("ignore")

SEED = 411
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "Eurovision_Data_2008_2024_update.csv"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
TAB = OUT / "tables"
for p in (OUT, FIG, TAB):
    p.mkdir(parents=True, exist_ok=True)

TARGET = "top10"
CAT = ["semi_final", "region", "language", "topic", "key_scale"]
NUM = ["year", "length_s", "bpm", "danceability", "onset_rate", "loudness",
       "dynamic_complexity", "dissonance", "spectral_centroid", "spectral_energy",
       "chords_changes_rate", "chords_strength", "total_words", "type_token_ratio",
       "compression_ratio", "sadness", "joy", "love", "anger", "fear",
       "ly_final_vote", "ly_final_recip", "ly_sf_vote", "ly_sf_recip"]

# variables in which missingness is created (name -> target rate)
MAR_VARS = {"danceability": .15, "loudness": .14, "spectral_energy": .14, "dynamic_complexity": .13,
            "onset_rate": .13, "spectral_centroid": .12, "bpm": .12, "dissonance": .12}
MCAR_VARS = {"total_words": .13, "type_token_ratio": .13, "joy": .13, "chords_strength": .12,
             "topic": .12, "compression_ratio": .12}
MISSING_VARS = list(MAR_VARS) + list(MCAR_VARS)

REGIONS = {
    "Nordic-Baltic": ["Sweden", "Norway", "Denmark", "Finland", "Iceland", "Estonia", "Latvia", "Lithuania"],
    "Western": ["United Kingdom", "Ireland", "France", "Germany", "Netherlands", "Belgium",
                "Switzerland", "Austria", "Luxembourg", "Australia"],
    "Mediterranean": ["Italy", "Spain", "Portugal", "Greece", "Cyprus", "Malta", "San Marino",
                      "Andorra", "Israel", "Turkey"],
    "Balkan": ["Serbia", "Croatia", "Slovenia", "Bosnia & Herzegovina", "Montenegro",
               "North Macedonia", "Albania", "Bulgaria", "Romania"],
    "Eastern": ["Russia", "Ukraine", "Belarus", "Moldova", "Poland", "Czechia", "Slovakia",
                "Hungary", "Georgia", "Armenia", "Azerbaijan"],
}


def save_json(name, obj):
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    (OUT / name).write_text(json.dumps(obj, indent=2, default=conv), encoding="utf-8")


def tidy():
    """Raw file -> analysis table (one row per entry). Returns (table, cleaning log)."""
    raw = pd.read_csv(RAW)
    log = {"raw_rows": len(raw), "raw_cols": raw.shape[1],
           "duplicate_rows": int(raw.duplicated().sum()),
           "duplicate_country_year": int(raw.duplicated(["year", "to_country"]).sum()),
           "repeated_titles": int(raw.song.duplicated().sum()),
           "zero_replay_heatmap": int((raw.average_replay_intensity == 0).sum()),
           "zero_comments": int((raw.comments == 0).sum()),
           "zero_ly_final": int((raw.LY_final_vote == 0).sum()),
           "over_3_min": int((raw["length(s)"] > 185).sum()),
           "language_strings": int(raw.lyrics_language.nunique())}

    region_of = {c: r for r, cs in REGIONS.items() for c in cs}
    assert set(raw.to_country) <= set(region_of), set(raw.to_country) - set(region_of)

    lang = np.where(raw.lyrics_english == 1, "English",
                    np.where(raw.lyrics_english_mix == 1, "Mixed", "Non-English"))
    d = pd.DataFrame({
        "country": raw.to_country.str.strip(),
        "semi_final": raw.sf_num.map({1.0: "SF1", 2.0: "SF2"}).fillna("Auto"),
        "region": raw.to_country.map(region_of),
        "language": lang,
        "topic": raw.topic,
        "key_scale": raw.key_edma_scale,
        "year": raw.year, "length_s": raw["length(s)"], "bpm": raw.bpm,
        "danceability": raw.danceability, "onset_rate": raw.onset_rate,
        "loudness": raw.loudness_ebu128_int, "dynamic_complexity": raw.dynamic_complexity,
        "dissonance": raw.dissonance, "spectral_centroid": raw.spectral_centroid,
        "spectral_energy": raw.spectral_energy, "chords_changes_rate": raw.chords_changes_rate,
        "chords_strength": raw.chords_strength, "total_words": raw.total_words.astype(float),
        "type_token_ratio": raw.type_token_ratio, "compression_ratio": raw.compression_size_reduction,
        "sadness": raw.sadness, "joy": raw.joy, "love": raw.love, "anger": raw.anger, "fear": raw.fear,
        "ly_final_vote": raw.LY_final_vote, "ly_final_recip": raw.LY_final_reciprocation,
        "ly_sf_vote": raw.LY_SF_vote, "ly_sf_recip": raw.LY_SF_reciprocation,
        TARGET: (raw.place_contest <= 10).astype(int),
        # post-contest YouTube metrics: kept only for the leakage sensitivity analysis
        "yt_log_views": np.log(raw.total_views), "yt_log_likes": np.log1p(raw.likes),
    })
    return d, log


def inject_missing(d, seed=SEED):
    """Create MAR (older years lose more audio features) and MCAR gaps. Target never touched."""
    rng = np.random.default_rng(seed)
    out = d.copy()
    z = (d.year - d.year.mean()) / d.year.std()
    for col, rate in MAR_VARS.items():
        lin = -1.4 * z.to_numpy()
        lo, hi = -15.0, 15.0
        for _ in range(60):                       # intercept giving the target rate
            mid = (lo + hi) / 2
            if (1 / (1 + np.exp(-(mid + lin)))).mean() > rate:
                hi = mid
            else:
                lo = mid
        out.loc[rng.random(len(d)) < 1 / (1 + np.exp(-(mid + lin))), col] = np.nan
    for col, rate in MCAR_VARS.items():
        out.loc[rng.random(len(d)) < rate, col] = np.nan
    return out


def load():
    """(complete table, table with gaps, train index, test index)."""
    full, _ = tidy()
    miss = inject_missing(full)
    tr, te = train_test_split(full.index, test_size=.25, stratify=full[TARGET], random_state=SEED)
    return full, miss, np.sort(tr), np.sort(te)


def xy(table, idx):
    return table.loc[idx, CAT + NUM].copy(), table.loc[idx, TARGET].copy()


class ChainedImputer(BaseEstimator, TransformerMixin):
    """Chained equations with predictive mean matching (numeric) and logistic draws (binary).

    Fitted on training data only; `method` may also be 'simple' (median / mode).
    """

    def __init__(self, method="pmm", n_iter=5, donors=5, seed=SEED):
        self.method = method
        self.n_iter = n_iter
        self.donors = donors
        self.seed = seed

    def _design(self, X):
        parts = [((X[NUM] - self.center_) / self.scale_).to_numpy()]
        names = list(NUM)
        for c in CAT:
            for lv in self.levels_[c][1:]:
                parts.append((X[c] == lv).to_numpy(float)[:, None])
                names.append(c)
        return np.column_stack(parts), np.array(names)

    def fit(self, X, y=None):
        self.median_ = X[NUM].median()
        self.mode_ = X[CAT].mode().iloc[0]
        self.center_ = X[NUM].mean()
        self.scale_ = X[NUM].std().replace(0, 1)
        self.levels_ = {c: sorted(X[c].dropna().unique()) for c in CAT}
        self.targets_ = [c for c in NUM + CAT if X[c].isna().any()]
        self.models_ = {}
        if self.method == "simple":
            return self
        filled = self._simple(X)
        rng = np.random.default_rng(self.seed)
        for _ in range(self.n_iter):
            for col in self.targets_:
                obs = X[col].notna().to_numpy()
                M, names = self._design(filled)
                M = M[:, names != col]
                if col in CAT:
                    mdl = LogisticRegression(max_iter=2000).fit(M[obs], X.loc[obs, col])
                    self.models_[col] = (mdl, None, None)
                    p = mdl.predict_proba(M[~obs])[:, 1]
                    filled.loc[~obs, col] = np.where(rng.random(len(p)) < p, mdl.classes_[1], mdl.classes_[0])
                else:
                    y_obs = X.loc[obs, col].to_numpy()
                    mdl = BayesianRidge().fit(M[obs], y_obs)
                    self.models_[col] = (mdl, mdl.predict(M[obs]), y_obs)
                    filled.loc[~obs, col] = self._match(col, mdl.predict(M[~obs]), rng)
        return self

    def _match(self, col, pred, rng):
        _, yhat, y_obs = self.models_[col]
        near = np.argsort(np.abs(pred[:, None] - yhat[None, :]), axis=1)[:, :self.donors]
        pick = rng.integers(0, self.donors, len(pred))
        return y_obs[near[np.arange(len(pred)), pick]]

    def _simple(self, X):
        out = X.copy()
        out[NUM] = out[NUM].fillna(self.median_)
        for c in CAT:
            out[c] = out[c].fillna(self.mode_[c])
        return out

    def transform(self, X):
        out = self._simple(X)
        if self.method == "simple":
            return out
        rng = np.random.default_rng(self.seed + 1)
        for _ in range(self.n_iter):
            for col in [c for c in self.targets_ if X[c].isna().any()]:
                mis = X[col].isna().to_numpy()
                M, names = self._design(out)
                M = M[mis][:, names != col]
                mdl = self.models_[col][0]
                if col in CAT:
                    p = mdl.predict_proba(M)[:, 1]
                    out.loc[mis, col] = np.where(rng.random(len(p)) < p, mdl.classes_[1], mdl.classes_[0])
                else:
                    out.loc[mis, col] = self._match(col, mdl.predict(M), rng)
        return out


ENGINEERED = ["words_per_s", "valence", "vote_strength", "vote_x_recip", "energy_dance"]
SKEWED = ["dynamic_complexity", "spectral_energy", "chords_changes_rate", "type_token_ratio",
          "joy", "sadness", "love", "anger", "fear", "length_s", "words_per_s"]


class Engineer(BaseEstimator, TransformerMixin):
    """Row-wise feature creation (no information shared between rows)."""

    def __init__(self, add=True):
        self.add = add

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if not self.add:
            return X
        X["words_per_s"] = X.total_words / X.length_s
        X["valence"] = X.joy + X.love - X.sadness - X.anger - X.fear
        X["vote_strength"] = (X.ly_final_vote + X.ly_sf_vote) / 2
        X["vote_x_recip"] = X.ly_final_vote * X.ly_final_recip
        X["energy_dance"] = X.spectral_energy * X.danceability
        return X


def encoder(num_cols, transform=True):
    """One-hot (first level dropped) + Yeo-Johnson for skewed columns + standardisation."""
    skew = [c for c in num_cols if transform and c in SKEWED]
    plain = [c for c in num_cols if c not in skew]
    return ColumnTransformer(
        [("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), CAT),
         ("skew", PowerTransformer(method="yeo-johnson"), skew),
         ("num", StandardScaler(), plain)],
        verbose_feature_names_out=False)
