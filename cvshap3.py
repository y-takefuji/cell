"""
Feature selection + leakage-free cross-validation pipeline (multi-seed)
-----------------------------------------------------------------------
Data      : data.csv  (binary target column 'vital.status', values 0/1)
            ground0 = alive (0), ground1 = death (1)
Methods   : RF, RF-SHAP, XGB, XGB-SHAP, GMM, HVGS, Spearman, DEA

Workflow (repeated for each seed in SEEDS)
  1. Rank all features on the FULL feature set; take top-9.
  2. Leakage-free 5-fold CV using top-9 features.
     Feature selection is re-done on the TRAINING part of each fold,
     then the matching classifier is fit on those columns and scored
     on the held-out part.
     CV classifier:
       RF, RF-SHAP            -> RandomForestClassifier
       XGB, XGB-SHAP          -> XGBClassifier
       GMM, HVGS, Spearman    -> RandomForestClassifier
       DEA                    -> RandomForestClassifier
  3. Top-8 features (all methods):
       Remove the highest-ranked feature from the dataset, then REFIT the
       scorer on the reduced dataset (n-1 features) and reselect top-8.

Seed dependence
  - Seed-dependent (stochastic): RF, RF-SHAP, XGB, XGB-SHAP
      RF      : bootstrap sampling and feature sub-sampling per split
      XGB     : row subsampling and column subsampling per tree
                (subsample=0.8, colsample_bytree=0.8; these make the
                 seed actually influence the trees)
      *-SHAP  : seed also controls the 100-instance SHAP sample
      CV      : fold split is seeded
  - Deterministic (no seed):      GMM, HVGS, Spearman, DEA
      scores do not depend on any random number; the seed is not used

Exact position rate (independent pairwise comparison)
  - set1 = bottom-8 features (the 8 lowest-ranked features on the full ranking)
  - set2 = top-8 features    (reselected top-8 from step 3)
  - For two runs A and B, exact position rate = matches / total comparisons,
    where each position of set1 and set2 is compared (same feature = match).
  - Every pair of runs is compared independently.
  - Reported value = mean over all pairwise rates.

DEA (death-associated features):
  - Binary features : Fisher's exact test, ground1 vs ground0
  - Continuous      : Welch's t-test,      ground1 vs ground0
  - Multiple testing: Benjamini-Hochberg adjusted p-values (p_adj)
  - Score           : -p_adj  (most significant death-associated feature = highest)

No scaling, no normalization, no transformation of any kind.
SHAP: RF-SHAP and XGB-SHAP compute SHAP values on 100 randomly
selected instances (seed-dependent), not the full dataset.
"""

import itertools
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from sklearn.ensemble import RandomForestClassifier
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

try:
    import shap
except ImportError:
    shap = None
try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

RANDOM_STATE = 42                       # fixed seed for GMM (deterministic scorer)
SEEDS = list(range(42, 52))             # 10 different seeds
N_SPLITS = 5
N_SHAP_SAMPLES = 100
TOP_K_MAIN = 9                          # top-k from full feature set
TOP_K_REDUCED = 8                       # top-k from reduced dataset
TARGET = "vital.status"
DATA_PATH = "data.csv"
RESULT_PATH = "result.csv"

GROUP_0 = 0                             # ground0 = alive
GROUP_1 = 1                             # ground1 = death

# XGB randomness: without subsampling, XGBoost with default settings is
# seed-independent. These settings make the seed control row and column
# sampling per tree.
XGB_PARAMS = dict(subsample=0.8, colsample_bytree=0.8)


# ---------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------
def load_data(path=DATA_PATH, target=TARGET):
    df = pd.read_csv(path)
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in {path}.")
    df = df.dropna(subset=[target])
    y = df[target].astype(int)
    if not set(y.unique()).issubset({GROUP_0, GROUP_1}):
        raise ValueError("Target must be binary (0/1).")
    X = df.drop(columns=[target]).select_dtypes(include=[np.number])
    X = X.fillna(X.median())
    return X, y


# ---------------------------------------------------------------------
# 2. Feature-scoring functions (higher score = more important)
#    Stochastic methods (RF, RF-SHAP, XGB, XGB-SHAP) take `seed`.
#    Deterministic methods (GMM, HVGS, Spearman, DEA) take no seed.
# ---------------------------------------------------------------------
def make_xgb(seed):
    if XGBClassifier is None:
        raise ImportError("Install xgboost: pip install xgboost")
    return XGBClassifier(random_state=seed, n_jobs=-1, **XGB_PARAMS)


def score_rf(X, y, seed):
    rf = RandomForestClassifier(random_state=seed, n_jobs=-1)
    rf.fit(X, y)
    return pd.Series(rf.feature_importances_, index=X.columns)


def score_rf_shap(X, y, seed):
    """RF-SHAP: mean |SHAP| on 100 randomly selected instances."""
    if shap is None:
        raise ImportError("Install shap: pip install shap")
    rf = RandomForestClassifier(random_state=seed, n_jobs=-1)
    rf.fit(X, y)

    n = min(N_SHAP_SAMPLES, len(X))
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(X), size=n, replace=False)
    X_sample = X.iloc[idx]

    explainer = shap.TreeExplainer(rf)
    sv = explainer.shap_values(X_sample)
    if isinstance(sv, list):
        sv = sv[1]
    elif np.ndim(sv) == 3:
        sv = sv[:, :, 1]
    return pd.Series(np.abs(sv).mean(axis=0), index=X.columns)


def score_xgb(X, y, seed):
    """XGB: fresh XGBClassifier (seeded row/column subsampling) fit on X."""
    xgb = make_xgb(seed)
    xgb.fit(X, y)
    return pd.Series(xgb.feature_importances_, index=X.columns)


def score_xgb_shap(X, y, seed):
    """XGB-SHAP: mean |SHAP| on 100 randomly selected instances."""
    if shap is None:
        raise ImportError("Install shap: pip install shap")
    xgb = make_xgb(seed)
    xgb.fit(X, y)

    n = min(N_SHAP_SAMPLES, len(X))
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(X), size=n, replace=False)
    X_sample = X.iloc[idx]

    explainer = shap.TreeExplainer(xgb)
    sv = explainer.shap_values(X_sample)
    if isinstance(sv, list):
        sv = sv[1]
    return pd.Series(np.abs(sv).mean(axis=0), index=X.columns)


def score_gmm(X, y=None):
    """GMM (unsupervised, deterministic): each raw column is fit with a
    default 2-component GaussianMixture; score = |difference of means|.
    The fixed RANDOM_STATE is used only for internal GMM initialization,
    so the scorer is independent of the loop seeds."""
    scores = {}
    for col in X.columns:
        v = X[col].values.reshape(-1, 1)
        gmm = GaussianMixture(n_components=2, random_state=RANDOM_STATE)
        gmm.fit(v)
        means = np.sort(gmm.means_.ravel())
        scores[col] = abs(means[1] - means[0])
    return pd.Series(scores)


def score_hvgs(X, y=None):
    """HVGS (unsupervised, deterministic): score = variance of each feature."""
    return X.var()


def score_spearman(X, y):
    """Spearman (deterministic): absolute rank correlation with target."""
    out = {}
    for col in X.columns:
        rho, _ = stats.spearmanr(X[col], y)
        out[col] = abs(rho) if not np.isnan(rho) else 0.0
    return pd.Series(out)


def score_dea(X, y):
    """DEA (death-associated features, deterministic):
      - binary feature    : Fisher's exact test, ground1 vs ground0
      - continuous feature: Welch's t-test,      ground1 vs ground0
      - Benjamini-Hochberg correction across all features (p_adj)
    Score = -p_adj. No log or other transformation is applied."""
    y = np.asarray(y)
    X_g1 = X[y == GROUP_1]      # ground1 = death
    X_g0 = X[y == GROUP_0]      # ground0 = alive

    names, p_values = [], []
    for col in X.columns:
        x1 = X_g1[col].dropna()
        x0 = X_g0[col].dropna()
        if len(x0) < 2 or len(x1) < 2:
            continue

        unique_vals = pd.unique(X[col].dropna())
        is_binary = set(unique_vals).issubset({0, 1})

        if is_binary:
            a = (x1 == 1).sum()
            b = (x1 == 0).sum()
            c = (x0 == 1).sum()
            d = (x0 == 0).sum()
            _, p = stats.fisher_exact([[a, b], [c, d]])
        else:
            _, p = stats.ttest_ind(x1, x0, equal_var=False)

        names.append(col)
        p_values.append(p)

    if not names:
        return pd.Series(dtype=float)

    p_adj = multipletests(np.asarray(p_values), method="fdr_bh")[1]
    scores = pd.Series(-p_adj, index=names)

    # Features that could not be tested are placed last
    missing = [c for c in X.columns if c not in names]
    if missing:
        scores = pd.concat([scores, pd.Series(-np.inf, index=missing)])
    return scores


# Deterministic scorers take no seed; stochastic scorers take a seed.
STOCHASTIC = {"RF", "RF-SHAP", "XGB", "XGB-SHAP"}

SCORERS = {
    "RF": score_rf,
    "RF-SHAP": score_rf_shap,
    "XGB": score_xgb,
    "XGB-SHAP": score_xgb_shap,
    "GMM": score_gmm,
    "HVGS": score_hvgs,
    "Spearman": score_spearman,
    "DEA": score_dea,
}

# Classifier used for cross-validation, per method
CV_CLASSIFIER = {
    "RF": "RF",
    "RF-SHAP": "RF",
    "XGB": "XGB",
    "XGB-SHAP": "XGB",
    "GMM": "RF",
    "HVGS": "RF",
    "Spearman": "RF",
    "DEA": "RF",
}


def make_cv_classifier(method, seed):
    """Return a fresh default classifier matching the method's CV assignment."""
    if CV_CLASSIFIER[method] == "XGB":
        return make_xgb(seed)
    return RandomForestClassifier(random_state=seed, n_jobs=-1)


def compute_scores(X, y, method, seed):
    """Dispatch to the right scorer; the seed is passed only to stochastic ones."""
    if method in STOCHASTIC:
        return SCORERS[method](X, y, seed)
    return SCORERS[method](X, y)


def rank_features(X, y, method, seed):
    """Feature names sorted by score, highest first."""
    scores = compute_scores(X, y, method, seed)
    return scores.sort_values(ascending=False, kind="mergesort").index.tolist()


def select_top_k(X, y, k, method, seed):
    return rank_features(X, y, method, seed)[:k]


# ---------------------------------------------------------------------
# 3. Cross-validation (feature selection repeated inside each fold)
# ---------------------------------------------------------------------
def ci95(scores):
    scores = np.asarray(scores)
    n = len(scores)
    mean = scores.mean()
    se = scores.std(ddof=1) / np.sqrt(n)
    t = stats.t.ppf(0.975, df=n - 1)
    return mean, mean - t * se, mean + t * se


def cv_accuracy(X, y, k, method, seed):
    """For each fold: select top-k on training part, fit matching classifier
    on those columns, score on held-out part."""
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    accs = []
    for train_idx, test_idx in cv.split(X, y):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]

        selected = select_top_k(X_tr, y_tr, k, method, seed)

        clf = make_cv_classifier(method, seed)
        clf.fit(X_tr[selected], y_tr)
        accs.append(clf.score(X_te[selected], y_te))
    return np.asarray(accs)


# ---------------------------------------------------------------------
# 4. Top-8 derivation (same procedure for every method)
# ---------------------------------------------------------------------
def top8_features(X, y, method, ranked_full, seed):
    """Remove the highest-ranked feature from the dataset, then REFIT the
    scorer on the reduced dataset (n-1 columns) and reselect top-8."""
    highest = ranked_full[0]
    X_reduced = X.drop(columns=[highest])
    assert highest not in X_reduced.columns
    assert X_reduced.shape[1] == X.shape[1] - 1
    return select_top_k(X_reduced, y, TOP_K_REDUCED, method, seed)


# ---------------------------------------------------------------------
# 5. Exact position rate (independent pairwise comparison)
# ---------------------------------------------------------------------
def pairwise_position_rate(run_a, run_b):
    """Exact position rate between two independent runs.
    Each position of set1 (bottom-8) and set2 (top-8) is compared between
    run_a and run_b. A match = same feature at the same position.
        rate = matches / total comparisons
    """
    matches, total = 0, 0
    for key in ("bottom8", "top8"):
        a, b = run_a[key], run_b[key]
        for pos in range(min(len(a), len(b))):
            total += 1
            if a[pos] == b[pos]:
                matches += 1
    return matches / total if total else np.nan


def mean_exact_position_rate(records):
    """Mean of all independent pairwise exact position rates across runs."""
    rates = [
        pairwise_position_rate(a, b)
        for a, b in itertools.combinations(records, 2)
    ]
    return float(np.nanmean(rates)) if rates else np.nan


# ---------------------------------------------------------------------
# 6. Main pipeline
# ---------------------------------------------------------------------
def main():
    X, y = load_data()
    print(f"Loaded: {X.shape[0]} samples, {X.shape[1]} numeric features")
    print(f"Seeds: {SEEDS}\n")

    results = {m: [] for m in SCORERS}

    for seed in SEEDS:
        print(f"===== seed {seed} =====")
        for method in SCORERS:
            try:
                ranked_full = rank_features(X, y, method, seed)
                top9 = ranked_full[:TOP_K_MAIN]
                bottom8 = ranked_full[-TOP_K_REDUCED:][::-1]           # set1
                top8 = top8_features(X, y, method, ranked_full, seed)  # set2

                acc9 = cv_accuracy(X, y, k=TOP_K_MAIN, method=method, seed=seed)

                results[method].append({
                    "seed": seed,
                    "cv_mean": float(acc9.mean()),
                    "top9": top9,
                    "bottom8": bottom8,
                    "top8": top8,
                    "full_ranking": ranked_full,
                })
                print(f"[{method}] top-9 CV acc = {acc9.mean():.3f}")
            except Exception as e:
                print(f"[{method}] skipped (seed {seed}): {e}")

    # -----------------------------------------------------------------
    # Diagnostic: number of distinct full rankings per method across seeds.
    # 1 = the method ignores the seed; >1 = the seed influences the result.
    # -----------------------------------------------------------------
    print("\n===== Seed-variation diagnostic =====")
    for method, recs in results.items():
        if not recs:
            continue
        distinct = len({tuple(r["full_ranking"]) for r in recs})
        print(f"{method:10s}: distinct full rankings across "
              f"{len(recs)} seeds = {distinct}")

    # -----------------------------------------------------------------
    # Summary across seeds
    # -----------------------------------------------------------------
    rows = []
    for method, recs in results.items():
        if not recs:
            continue
        cvs = np.array([r["cv_mean"] for r in recs])
        if len(cvs) > 1:
            m, lo, hi = ci95(cvs)
        else:
            m, lo, hi = cvs[0], np.nan, np.nan

        mean_epr = mean_exact_position_rate(recs)

        rows.append({
            "method": method,
            "CV_accuracy_top9_mean": round(m, 3),
            "CI95": f"[{lo:.3f}, {hi:.3f}]",
            "mean_exact_position_rate_10_runs": round(mean_epr, 3),
            "top_9_features_seed42": "; ".join(recs[0]["top9"]),
            "bottom_8_features_seed42": "; ".join(recs[0]["bottom8"]),
            "top_8_features_seed42": "; ".join(recs[0]["top8"]),
        })

    summary = pd.DataFrame(rows)
    summary.to_csv(RESULT_PATH, index=False, encoding="utf-8-sig")

    print(f"\nSaved summary to {RESULT_PATH}\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()