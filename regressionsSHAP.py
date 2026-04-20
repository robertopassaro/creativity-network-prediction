"""
Purpose
-------
Evaluate multiple regression models on story-level feature tables and generate SHAP-based
feature-importance explanations.

For each network builder dataset (TFMN; co-occurrence WS2/WS3/WS4 with/without pronouns),
the script loads the corresponding augmented feature table (structural + alpha + emotions),
filters out rows with unresolved seed issues (alpha_reason starting with 'seed_issue'),
and runs 4-fold cross-validation for a fixed set of regressors (Linear, SGD, DT, RF, GB,
AdaBoost, Bagging, KNN, MLP, XGB).

For each (dataset × model), it compute RMSE, MAE Pearson and Spearman correlations
and saves a per-story prediction table (ID, y_true, y_pred_cv).

It then computes SHAP explanations per model and dataset (TreeExplainer for tree models,
LinearExplainer for linear models, Sampling/Kernel-style explainers for MLP/Bagging),
and saves:
- SHAP bar plot (mean |SHAP| ranking)
- SHAP beeswarm plot
- CSV of mean absolute SHAP importances (per feature)

Hyperparameters can be either:
- hard-coded in this script (defaults), or
- overridden by a best_hparams_summary.csv produced by reg_best_hparams.py (optional argument).

-----------------
Input :
  - net_features/<builder>/Spread_<builder>_r50_net_features.csv
    (must contain TARGET and all predictors listed in PREDICTORS_WANTED; drops NaN/inf rows)

Output:
  - results/regression_cv_results/<timestamp>/
      * <dataset>__<model>_predictions.csv
      * master_summary.txt
      * master_summary.csv
      * errors.csv (only if any stage fails)
      * shap_explainability/<dataset>/<model>/
          - <dataset>__<model>_SHAP_bar.png
          - <dataset>__<model>_SHAP_beeswarm.png
          - <dataset>__<model>_SHAP_importances.csv

Notes
-----
- CV is deterministic (KFold shuffle=True, random_state=46).
- The target is set by TARGET (default: 'mean_raters'); predictors are controlled by
  PREDICTORS_WANTED.
"""

import os, sys, datetime as dt
import numpy as np
import pandas as pd
import shap

from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    AdaBoostRegressor,
    BaggingRegressor,
)
from scipy.stats import pearsonr, spearmanr
from sklearn.base import clone
from xgboost import XGBRegressor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import Parallel, delayed

# --------------------
# Config
# --------------------
TARGET = "rating_n"  # change here for single-rater evaluations. Pick one of the rating_[h,j,k,n] column

PREDICTORS_WANTED = [
    "diameter_lcc",
    "aspl_lcc",
    "density",
    "avg_local_clustering",
    "pagerank_s_over_n_lcc",
    "n_nodes",
    "n_edges",
    "alpha_prompt1",
    "alpha_prompt2",
    "alpha_prompt3",
    "anger",
    "trust",
    "surprise",
    "disgust",
    "joy",
    "sadness",
    "fear",
    "anticipation"
]

# --------------------
# Names for SHAP plots
# --------------------
FEATURE_NAME_MAP = {
    "diameter_lcc": "diameter",
    "aspl_lcc": "aspl",
    "avg_local_clustering": "avg_clustering",
    "pagerank_s_over_n_lcc": "pagerank_centr.",
}

def pretty_feature_names(feature_names):
    return [FEATURE_NAME_MAP.get(f, f) for f in feature_names]


INPUT_FILES = {
    "coocc_ws2": "net_features/coocc_WS2/Spread_coocc_WS2_r50_net_features.csv",
    "coocc_ws3": "net_features/coocc_WS3/Spread_coocc_WS3_r50_net_features.csv",
    "coocc_ws4": "net_features/coocc_WS4/Spread_coocc_WS4_r50_net_features.csv",
    "coocc_p_ws2": "net_features/coocc_p_WS2/Spread_coocc_p_WS2_r50_net_features.csv",
    "coocc_p_ws3": "net_features/coocc_p_WS3/Spread_coocc_p_WS3_r50_net_features.csv",
    "coocc_p_ws4": "net_features/coocc_p_WS4/Spread_coocc_p_WS4_r50_net_features.csv",
    "TFMN": "net_features/TFMN/Spread_TFMN_r50_net_features.csv"
}

DISPLAY_NAME = {
    "coocc_ws2": "coocc_ws2",
    "coocc_ws3": "coocc_ws3",
    "coocc_ws4": "coocc_ws4",
    "coocc_p_ws2": "coocc_p_ws2",
    "coocc_p_ws3": "coocc_p_ws3",
    "coocc_p_ws4": "coocc_p_ws4",
    "TFMN": "TFMN",
}

'''
The following is the hyperparameter setting found with reg_best_hparams.py.
For a fast run, just run the code as it is. This code allows also to take 
a hparams search from reg_best_hparams.py as input, in order to update the hparams
for a specific setting (e.g. single rater regression).
'''
# Decision Tree
DT_MAX_DEPTH = 4
DT_MIN_SAMPLES_LEAF = 3
DT_MIN_IMPURITY_DECREASE = 0.001

# Random Forest
RF_N_ESTIMATORS = 500
RF_MAX_DEPTH = None
RF_MIN_SAMPLES_LEAF = 5
RF_MAX_FEATURES = 0.7
RF_BOOTSTRAP = True

# XGBoost
XGB_N_ESTIMATORS = 600
XGB_MAX_DEPTH = 3
XGB_LEARNING_RATE = 0.01
XGB_MIN_CHILD_WEIGHT = 1
XGB_REG_LAMBDA = 1.0
XGB_REG_ALPHA = 0.1
XGB_SUBSAMPLE = 0.9
XGB_COLSAMPLE_BYTREE = 0.6
XGB_GAMMA = 0.3

# Gradient Boosting
GB_MAX_DEPTH = 2
GB_MIN_SAMPLES_LEAF = 3
GB_LEARNING_RATE = 0.01
GB_N_ESTIMATORS = 800
GB_SUBSAMPLE = 0.7

# Bagging
BAG_N_ESTIMATORS = 200
BAG_BASE_MAX_DEPTH = 12
BAG_BASE_MIN_SAMPLES_LEAF = 5
BAG_MAX_FEATURES = 0.6
BAG_BOOTSTRAP_FEATURES = False
BAG_MAX_SAMPLES = 0.8
BAG_BOOTSTRAP = True

# KNN
KNN_N_NEIGHBORS = 15
KNN_P = 1
KNN_WEIGHTS = "distance"

# MLP
MLP_HIDDEN = (256,)
MLP_ACTIVATION = "tanh"
MLP_ALPHA = 0.0003
MLP_SOLVER = "adam"
MLP_LR_INIT = 0.001
MLP_LEARNING_RATE = "adaptive"
MLP_BATCH_SIZE = 128

CV = KFold(n_splits=4, shuffle=True, random_state=46)
OUT_DIR = os.path.join("results/regression_cv_results", dt.datetime.now().strftime("%Y%m%d_%H%M%S"))

COLUMN_ALIASES = {}

# --------------------
# Optional hyperparameter overrides (from reg_best_hparams.py output)
# --------------------
HPARAMS_CSV = None          # user-provided path to best_hparams_summary.csv (optional)
HPARAMS_OVERRIDE = None     # loaded dict: reg_code -> {param_name: value}


def _coerce_hparam(v):
    """Coerce CSV-loaded values into Python/estimator-friendly types."""
    import ast as _ast
    import re as _re

    _num_re = _re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")

    if v is None:
        return None

    # numpy scalar types
    try:
        import numpy as _np
        if isinstance(v, (_np.integer,)):
            return int(v)
        if isinstance(v, (_np.floating,)):
            fv = float(v)
            # keep 1.0 as float (often means "100%"), but convert >=2.0 to int for count-like params
            if fv.is_integer() and abs(fv) >= 2:
                return int(fv)
            return float(fv)
        if isinstance(v, (_np.bool_,)):
            return bool(v)
    except Exception:
        pass

    if isinstance(v, bool):
        return v

    if isinstance(v, int):
        return int(v)

    if isinstance(v, float):
        fv = float(v)
        if fv.is_integer() and abs(fv) >= 2:
            return int(fv)
        return float(fv)

    if isinstance(v, str):
        s = v.strip()
        if s.lower() in {"none", "null"}:
            return None
        if s.lower() in {"true", "false"}:
            return s.lower() == "true"

        # numeric strings: "0.005", "2000", "1e-4", ...
        if _num_re.match(s):
            fv = float(s)
            if fv.is_integer() and abs(fv) >= 2:
                return int(fv)
            return float(fv)

        # tuples/lists from string repr, e.g. "(128,)" for hidden_layer_sizes
        if (s.startswith("(") and s.endswith(")")) or (s.startswith("[") and s.endswith("]")):
            try:
                return _ast.literal_eval(s)
            except Exception:
                return s

        return s

    return v


def _load_best_hparams_summary(csv_path):
    """Read best_hparams_summary.csv and return dict: regressor_code -> params dict."""
    df = pd.read_csv(csv_path)
    if "regressor" not in df.columns:
        raise ValueError("Missing required column 'regressor' in hyperparameter CSV")

    out = {}
    param_cols = [c for c in df.columns if c.startswith("param__")]
    for _, row in df.iterrows():
        code = str(row["regressor"]).strip()
        if not code or code.lower() == "nan":
            continue

        # RF/DT search spaces allow max_depth=None; it may round-trip as NaN.
        allow_nan_as_none = {"max_depth"} if code in {"RF", "DT"} else set()

        params = {}
        for c in param_cols:
            k = c[len("param__"):]
            v = row.get(c, np.nan)
            if pd.isna(v):
                if k in allow_nan_as_none:
                    params[k] = None
                continue
            params[k] = _coerce_hparam(v)

        if params:
            out[code] = params
    return out


def _apply_hparams_to_reg_models(best):
    """Mutate REG_MODELS objects in-place to use the tuned hyperparameters."""
    if not best:
        return

    name_to_code = {
        "DecisionTree": "DT",
        "RandomForest": "RF",
        "GradientBoost": "GB",
        "KNN": "KNN",
        "MLP": "MLP",
        "Bagging": "BAG",
        "XGB": "XGB",
    }

    for mname, model in REG_MODELS:
        code = name_to_code.get(mname)
        if not code or code not in best:
            continue

        params = dict(best[code])

        # Pipeline models: push params to the estimator step ("est")
        if isinstance(model, Pipeline):
            valid = model.get_params(deep=True)
            piped = {f"est__{k}": v for k, v in params.items() if f"est__{k}" in valid}
            if piped:
                model.set_params(**piped)
            continue

        # Bagging: base_* params apply to the DecisionTree base estimator
        if mname == "Bagging":
            valid = model.get_params(deep=True)
            base_params = {k.replace("base_", ""): v for k, v in params.items() if k.startswith("base_")}
            bag_params = {k: v for k, v in params.items() if not k.startswith("base_")}

            if base_params:
                base_est = DecisionTreeRegressor(random_state=46, **base_params)
                if "estimator" in valid:
                    bag_params["estimator"] = base_est
                elif "base_estimator" in valid:
                    bag_params["base_estimator"] = base_est

            filtered = {k: v for k, v in bag_params.items() if k in valid}
            if filtered:
                model.set_params(**filtered)
            continue

        # Plain estimators
        valid = model.get_params(deep=True)
        filtered = {k: v for k, v in params.items() if k in valid}
        if filtered:
            model.set_params(**filtered)


def _maybe_load_and_apply_hparams():
    """Load HPARAMS_CSV (if provided) and apply to models; print which path is used."""
    global HPARAMS_OVERRIDE
    if not HPARAMS_CSV:
        print("[hparams] No hyperparameter CSV provided → using hard-coded hyperparameters.")
        HPARAMS_OVERRIDE = None
        return

    try:
        HPARAMS_OVERRIDE = _load_best_hparams_summary(HPARAMS_CSV)
        if not HPARAMS_OVERRIDE:
            print(f"[hparams] CSV provided but no parameters found → using hard-coded hyperparameters: {HPARAMS_CSV}")
            HPARAMS_OVERRIDE = None
            return
        _apply_hparams_to_reg_models(HPARAMS_OVERRIDE)
        print(f"[hparams] Using tuned hyperparameters from: {HPARAMS_CSV}")
    except Exception as e:
        print(f"[hparams] Failed to load/apply hyperparameter CSV → using hard-coded hyperparameters. Error: {e}")
        HPARAMS_OVERRIDE = None


# ---- SHAP speed knobs ----
EXPLAIN_BG_MAX = 64            # background rows cap
EXPLAIN_NSAMPLES = 256         # SHAP evaluations for Sampling/Kernel
EXPLAIN_MAX_TEST = 300         # per-fold cap of explained test points
PARALLEL_FOLDS = False         # SHAP across disabled
N_JOBS = min(8, (os.cpu_count() or 8))

# --------------------
# Models
# --------------------
REG_MODELS = [
    ("Linear", Pipeline([("scaler", StandardScaler()), ("est", LinearRegression())])),

    ("DecisionTree", DecisionTreeRegressor(random_state=46,
                                           max_depth=DT_MAX_DEPTH,
                                           min_samples_leaf=DT_MIN_SAMPLES_LEAF,
                                           min_impurity_decrease=DT_MIN_IMPURITY_DECREASE)),

    ("RandomForest", RandomForestRegressor(
        n_estimators=RF_N_ESTIMATORS, random_state=46, n_jobs=1,
        max_depth=RF_MAX_DEPTH, min_samples_leaf=RF_MIN_SAMPLES_LEAF,
        max_features=RF_MAX_FEATURES,
        bootstrap=RF_BOOTSTRAP)),

    ("GradientBoost", GradientBoostingRegressor(
        random_state=46,
        max_depth=GB_MAX_DEPTH,
        min_samples_leaf=GB_MIN_SAMPLES_LEAF,
        learning_rate=GB_LEARNING_RATE,
        n_estimators=GB_N_ESTIMATORS,
        subsample=GB_SUBSAMPLE
    )),

    ("KNN", Pipeline([
        ("scaler", StandardScaler()),
        ("est", KNeighborsRegressor(
            n_neighbors=KNN_N_NEIGHBORS,
            weights=KNN_WEIGHTS,
            p=KNN_P
        ))
    ])),

    ("Bagging", BaggingRegressor(
        estimator=DecisionTreeRegressor(random_state=46,
                                         max_depth=BAG_BASE_MAX_DEPTH,
                                         min_samples_leaf=BAG_BASE_MIN_SAMPLES_LEAF),
        n_estimators=BAG_N_ESTIMATORS,
        random_state=46,
        n_jobs=1,
        bootstrap=BAG_BOOTSTRAP,
        bootstrap_features=BAG_BOOTSTRAP_FEATURES,
        max_features=BAG_MAX_FEATURES,
        max_samples=BAG_MAX_SAMPLES
    )),

    ("AdaBoost", AdaBoostRegressor(random_state=46, n_estimators=800, learning_rate=0.05)),

    ("MLP", Pipeline([
        ("scaler", StandardScaler()),
        ("est", MLPRegressor(
            hidden_layer_sizes=MLP_HIDDEN,
            activation=MLP_ACTIVATION,
            alpha=MLP_ALPHA,
            solver=MLP_SOLVER,
            learning_rate_init=MLP_LR_INIT,
            learning_rate=MLP_LEARNING_RATE,
            batch_size=MLP_BATCH_SIZE,
            early_stopping=True,
            max_iter=2000,
            random_state=46
        ))
    ])),

    ("SGD", Pipeline([
        ("scaler", StandardScaler()),
        ("est", SGDRegressor(loss="squared_error", penalty="elasticnet",
                             l1_ratio=0.2, alpha=3e-4,
                             max_iter=20000, random_state=46))
    ])),

    ("XGB", XGBRegressor(
        objective="reg:squarederror", n_estimators=XGB_N_ESTIMATORS,
        max_depth=XGB_MAX_DEPTH, learning_rate=XGB_LEARNING_RATE,
        subsample=XGB_SUBSAMPLE, colsample_bytree=XGB_COLSAMPLE_BYTREE,
        reg_lambda=XGB_REG_LAMBDA, reg_alpha=XGB_REG_ALPHA,
        min_child_weight=XGB_MIN_CHILD_WEIGHT, gamma=XGB_GAMMA,
        tree_method="hist",
        random_state=46, n_jobs=1, enable_categorical=False,
        missing=np.nan, eval_metric="rmse", verbosity=0))
]


# --------------------
# Helpers
# --------------------
def _rename_aliases(df):
    to_rename = {c: COLUMN_ALIASES[c] for c in df.columns if c in COLUMN_ALIASES}
    return df.rename(columns=to_rename) if to_rename else df


def load_xy(path):
    df = pd.read_csv(path)
    df = _rename_aliases(df)

    # EXCLUDE rows with unresolved seed issues (works for all CSVs that have alpha_reason)
    if "alpha_reason" in df.columns:
        df = df[~df["alpha_reason"].astype(str).str.startswith("seed_issue", na=False)]

    needed = [TARGET] + PREDICTORS_WANTED
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"{os.path.basename(path)} missing columns: {missing}")
    cols = needed + (["ID"] if "ID" in df.columns else [])
    df = df[cols].replace([np.inf, -np.inf], np.nan).dropna(axis=0)

    X = df[PREDICTORS_WANTED].astype(np.float32).values
    y = df[TARGET].astype(np.float32).values
    ids = df["ID"].astype(str).values if "ID" in df.columns else np.arange(len(df)).astype(str)
    return X, y, ids


def _fmt_line(model_name, rmse, mae, pr, sr):
    return f"{model_name:13s}  RMSE={rmse:.3f}  MAE={mae:.3f}  Pearson={pr:.3f}  Spearman={sr:.3f}"


def _safe_tag(s):
    return s.replace(" ", "_").replace("/", "_")


# --------------------
# SHAP helpers for multiple models
# --------------------
EXPLAINABLE = {"Linear","SGD","DecisionTree","RandomForest","GradientBoost","AdaBoost","MLP","XGB", "Bagging"}

def _split_pipeline(m):
    """Return (prep, est) where prep is a transform function and est is the fitted estimator."""
    from sklearn.pipeline import Pipeline
    if isinstance(m, Pipeline):
        # assume last step is the estimator named "est"
        steps = m.steps
        prep = Pipeline(steps[:-1]) if len(steps) > 1 else None
        est  = steps[-1][1]
        return prep, est
    return None, m

def _fit_transform(model, X_tr, y_tr, X_te):
    """Fit model; return (fitted_model, X_tr_t, X_te_t, est_object)."""
    prep, est = _split_pipeline(model)
    if prep is not None:
        prep.fit(X_tr, y_tr)
        X_tr_t = prep.transform(X_tr)
        X_te_t = prep.transform(X_te)
        est.fit(X_tr_t, y_tr)
        return (model, X_tr_t, X_te_t, est)  # model is fitted via its est
    else:
        est.fit(X_tr, y_tr)
        return (est, X_tr, X_te, est)

def _make_explainer(model_name, est, X_background):
    # cap background
    if X_background.shape[0] > EXPLAIN_BG_MAX:
        rng = np.random.RandomState(46)
        idx = rng.choice(X_background.shape[0], EXPLAIN_BG_MAX, replace=False)
        X_background = X_background[idx]

    if model_name in {"XGB","RandomForest","DecisionTree","GradientBoost","AdaBoost"}:
        return shap.TreeExplainer(est)

    if model_name in {"Linear","SGD"}:
        return shap.LinearExplainer(est, X_background)

    if model_name in {"MLP","Bagging"}:
        # prefer SamplingExplainer; fallback to Kernel/Explainer if not available
        if hasattr(shap, "SamplingExplainer"):
            return shap.SamplingExplainer(est.predict, X_background)
        if hasattr(shap, "KernelExplainer"):
            return shap.KernelExplainer(est.predict, X_background)
        return shap.Explainer(est.predict, X_background)

    return shap.Explainer(est, X_background)

def pretty_feature_names(feature_names):
    return [FEATURE_NAME_MAP.get(f, f) for f in feature_names]

# --------------------
# SHAP explainability
# --------------------
def explain_xgb_dataset(X, y, feature_names, dataset_name, base_out):
    shap_dir = os.path.join(base_out, "shap_explainability", _safe_tag(dataset_name), "XGB")
    os.makedirs(shap_dir, exist_ok=True)

    tag = _safe_tag(dataset_name)
    png_bar = os.path.join(shap_dir, f"{tag}__XGB_SHAP_bar.png")
    png_bees = os.path.join(shap_dir, f"{tag}__XGB_SHAP_beeswarm.png")
    csv_imp = os.path.join(shap_dir, f"{tag}__XGB_SHAP_importances.csv")
    npz_raw = os.path.join(shap_dir, f"{tag}__XGB_SHAP_values.npz")

    model = XGBRegressor(
        objective="reg:squarederror", n_estimators=XGB_N_ESTIMATORS,
        max_depth=XGB_MAX_DEPTH, learning_rate=XGB_LEARNING_RATE,
        subsample=XGB_SUBSAMPLE, colsample_bytree=XGB_COLSAMPLE_BYTREE,
        reg_lambda=XGB_REG_LAMBDA, reg_alpha=XGB_REG_ALPHA,
        min_child_weight=XGB_MIN_CHILD_WEIGHT, tree_method="hist",
        random_state=46, n_jobs=1, enable_categorical=False,
        missing=np.nan, eval_metric="rmse", verbosity=0
    )

    # optional tuned hyperparameters from reg_best_hparams.py
    if HPARAMS_OVERRIDE and "XGB" in HPARAMS_OVERRIDE:
        valid = model.get_params()
        tuned = {k: v for k, v in HPARAMS_OVERRIDE["XGB"].items() if k in valid}
        if tuned:
            model.set_params(**tuned)

    shap_list, X_list, base_vals = [], [], []
    for tr_idx, te_idx in CV.split(X, y):
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_te = X[te_idx]
        model.fit(X_tr, y_tr)
        explainer = shap.TreeExplainer(model)
        vals = explainer.shap_values(X_te)
        shap_list.append(vals)
        X_list.append(X_te)
        ev = explainer.expected_value
        base_vals.append(float(np.ravel(ev)[0]))

    shap_all = np.concatenate(shap_list, axis=0)
    X_all = np.concatenate(X_list, axis=0)
    base_val = float(np.mean(base_vals))

    disp_names = pretty_feature_names(feature_names)

    # numeric importances
    mean_abs = np.abs(shap_all).mean(axis=0)
    imp_df = pd.DataFrame({
        "feature": feature_names,
        "feature_display": disp_names,
        "mean_abs_shap": mean_abs
    }).sort_values("mean_abs_shap", ascending=False)
    imp_df.to_csv(csv_imp, index=False)

    # bar
    plt.figure(figsize=(7, 5))
    shap.summary_plot(
        shap_all,
        feature_names=disp_names,
        plot_type="bar",
        max_display=shap_all.shape[1],
        show=False
    )
    plt.tight_layout()
    plt.savefig(png_bar, dpi=300)
    plt.close()

    # beeswarm
    exp = shap.Explanation(
        values=shap_all,
        base_values=np.full(shap_all.shape[0], base_val, dtype=np.float32),
        data=X_all,
        feature_names=disp_names
    )
    plt.figure(figsize=(9, 6))
    shap.plots.beeswarm(exp, max_display=shap_all.shape[1], show=False)
    plt.tight_layout()
    plt.savefig(png_bees, dpi=300)
    plt.close()


def explain_gb_dataset(X, y, feature_names, dataset_name, base_out):
    """SHAP for GradientBoostingRegressor across CV folds."""
    shap_dir = os.path.join(base_out, "shap_explainability", _safe_tag(dataset_name), "GradientBoost")
    os.makedirs(shap_dir, exist_ok=True)

    tag = _safe_tag(dataset_name)
    png_bar  = os.path.join(shap_dir, f"{tag}__GB_SHAP_bar.png")
    png_bees = os.path.join(shap_dir, f"{tag}__GB_SHAP_beeswarm.png")
    csv_imp  = os.path.join(shap_dir, f"{tag}__GB_SHAP_importances.csv")
    npz_raw  = os.path.join(shap_dir, f"{tag}__GB_SHAP_values.npz")

    model = GradientBoostingRegressor(
        random_state=46,
        max_depth=GB_MAX_DEPTH,
        min_samples_leaf=GB_MIN_SAMPLES_LEAF,
        learning_rate=GB_LEARNING_RATE,
        n_estimators=GB_N_ESTIMATORS,
        subsample=GB_SUBSAMPLE
    )

    # optional tuned hyperparameters from reg_best_hparams.py
    if HPARAMS_OVERRIDE and "GB" in HPARAMS_OVERRIDE:
        valid = model.get_params()
        tuned = {k: v for k, v in HPARAMS_OVERRIDE["GB"].items() if k in valid}
        if tuned:
            model.set_params(**tuned)

    shap_list, X_list, base_vals = [], [], []
    for tr_idx, te_idx in CV.split(X, y):
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_te = X[te_idx]
        model.fit(X_tr, y_tr)
        explainer = shap.TreeExplainer(model)
        vals = explainer.shap_values(X_te)
        shap_list.append(vals)
        X_list.append(X_te)
        ev = explainer.expected_value
        base_vals.append(float(np.ravel(ev)[0]))

    shap_all = np.concatenate(shap_list, axis=0)
    X_all = np.concatenate(X_list, axis=0)
    base_val = float(np.mean(base_vals))

    disp_names = pretty_feature_names(feature_names)

    # numeric importances
    mean_abs = np.abs(shap_all).mean(axis=0)
    imp_df = pd.DataFrame({
        "feature": feature_names,
        "feature_display": disp_names,
        "mean_abs_shap": mean_abs
    }).sort_values("mean_abs_shap", ascending=False)
    imp_df.to_csv(csv_imp, index=False)

    # bar
    plt.figure(figsize=(7, 5))
    shap.summary_plot(
        shap_all,
        feature_names=disp_names,
        plot_type="bar",
        max_display=shap_all.shape[1],
        show=False
    )
    plt.tight_layout()
    plt.savefig(png_bar, dpi=300)
    plt.close()

    # beeswarm
    exp = shap.Explanation(
        values=shap_all,
        base_values=np.full(shap_all.shape[0], base_val, dtype=np.float32),
        data=X_all,
        feature_names=disp_names
    )
    plt.figure(figsize=(9, 6))
    shap.plots.beeswarm(exp, max_display=shap_all.shape[1], show=False)
    plt.tight_layout()
    plt.savefig(png_bees, dpi=300)
    plt.close()


def bagging_tree_shap(est_bag, X_te_t):
    """
    Average per-tree SHAP for a Bagging ensemble of DecisionTrees.
    Returns an array shaped like shap_values for X_te_t, or None.
    """
    if not hasattr(est_bag, "estimators_"):
        return None
    trees = getattr(est_bag, "estimators_", [])
    if not trees:
        return None

    shap_sum = None
    for tree in trees:
        expl = shap.TreeExplainer(tree)
        vals = expl.shap_values(X_te_t)
        vals = np.array(vals)
        shap_sum = vals if shap_sum is None else shap_sum + vals
    n = max(1, len(trees))
    return shap_sum / float(n)



def explain_models_dataset(mname, model, X, y, CV):
    """
    Compute SHAP values for a model over CV folds, faster:
    - cap background
    - cap test rows per fold
    - use SamplingExplainer for MLP/Bagging
    - parallelize across folds
    Returns: shap_values_array, X_explained_array, expected_value_float
    """

    def _one_fold(tr_idx, te_idx):
        # fit and transform using your existing helper
        fitted, X_tr_t, X_te_t, est = _fit_transform(clone(model), X[tr_idx], y[tr_idx], X[te_idx])

        # subsample test rows for explanation
        X_te_small = X_te_t

        # Fast path for Bagging of trees
        vals = None
        if mname == "Bagging" and hasattr(est, "estimators_"):
            fast_vals = bagging_tree_shap(est, X_te_small)
            if fast_vals is not None:
                vals = fast_vals

        if vals is None:
            explainer = _make_explainer(mname, est, X_tr_t)
            # nsamples only for explainers that accept it
            try:
                vals = explainer.shap_values(X_te_small, nsamples=EXPLAIN_NSAMPLES)
            except TypeError:
                vals = explainer.shap_values(X_te_small)

        # normalize expected_value to scalar
        ev = getattr(explainer, "expected_value", 0.0) if 'explainer' in locals() else 0.0
        if np.ndim(ev):
            ev = np.ravel(ev)[0]
        ev = float(ev)

        return np.array(vals), X_te_small, ev

    splits = list(CV.split(X, y))
    if PARALLEL_FOLDS:
        out = Parallel(n_jobs=N_JOBS, backend="loky")(delayed(_one_fold)(tr, te) for tr, te in splits)
    else:
        out = [_one_fold(tr, te) for tr, te in splits]

    shap_chunks, X_chunks, base_vals = zip(*out)
    shap_all = np.concatenate(shap_chunks, axis=0)
    X_all = np.concatenate(X_chunks, axis=0)
    base_val = float(np.mean(base_vals) if len(base_vals) else 0.0)
    return shap_all, X_all, base_val


def save_shap_outputs(mname, shap_all, X_all, base_val, feature_names, dataset_name, base_out):
    shap_dir = os.path.join(base_out, "shap_explainability", _safe_tag(dataset_name), mname)  # <- add model
    os.makedirs(shap_dir, exist_ok=True)
    tag = _safe_tag(dataset_name)

    png_bar  = os.path.join(shap_dir, f"{tag}__{mname}_SHAP_bar.png")
    png_bees = os.path.join(shap_dir, f"{tag}__{mname}_SHAP_beeswarm.png")
    csv_imp  = os.path.join(shap_dir, f"{tag}__{mname}_SHAP_importances.csv")
    npz_raw  = os.path.join(shap_dir, f"{tag}__{mname}_SHAP_values.npz")

    # numeric importances
    disp_names = pretty_feature_names(feature_names)

    mean_abs = np.abs(shap_all).mean(axis=0)
    pd.DataFrame({
        "feature": feature_names,
        "feature_display": disp_names,
        "mean_abs_shap": mean_abs}).sort_values("mean_abs_shap", ascending=False).to_csv(csv_imp, index=False)

    plt.figure(figsize=(7,5))
    shap.summary_plot(
        shap_all,
        feature_names=disp_names,
        plot_type="bar",
        max_display=shap_all.shape[1],
        show=False
    )
    plt.tight_layout()
    plt.savefig(png_bar, dpi=300)
    plt.close()

    exp = shap.Explanation(
        values=shap_all,
        base_values=np.full(shap_all.shape[0], float(base_val), dtype=np.float32),
        data=X_all,
        feature_names=disp_names
    )
    plt.figure(figsize=(9,6))
    shap.plots.beeswarm(exp, max_display=shap_all.shape[1], show=False)
    plt.tight_layout()
    plt.savefig(png_bees, dpi=300)
    plt.close()

# --------------------
# Main
# --------------------

def main(base_dir="."):
    os.makedirs(OUT_DIR, exist_ok=True)
    _maybe_load_and_apply_hparams()
    summary_lines, errors = [], []

    for key, rel in INPUT_FILES.items():
        disp = DISPLAY_NAME.get(key, key)
        path = os.path.join(base_dir, rel)

        # -------------------------------
        # 1. Load data
        # -------------------------------
        try:
            X, y, ids = load_xy(path)
        except Exception as e:
            errors.append({"dataset": disp, "file": path, "stage": "load_xy", "error": str(e)})
            continue

        # -------------------------------
        # 2. Regression metrics
        # -------------------------------
        header = f"=== {disp} ==="
        print("\n" + header)
        summary_lines.append("\n" + header)

        for mname, model in REG_MODELS:
            try:
                y_pred = cross_val_predict(model, X, y, cv=CV, n_jobs=N_JOBS)
                if np.isnan(y_pred).any():
                    raise ValueError(f"{mname} produced NaN predictions")

                rmse = float(np.sqrt(mean_squared_error(y, y_pred)))
                mae = float(mean_absolute_error(y, y_pred))
                pearson_r = float(pearsonr(y, y_pred)[0])
                spearman_r = float(spearmanr(y, y_pred)[0])

                line = _fmt_line(mname, rmse, mae, pearson_r, spearman_r)
                print(line)
                summary_lines.append(line)

                pd.DataFrame({
                    "ID": ids,
                    "y_true": y,
                    "y_pred_cv": y_pred
                }).to_csv(
                    os.path.join(OUT_DIR, f"{_safe_tag(disp)}__{mname}_predictions.csv"),
                    index=False
                )

            except Exception as e:
                errors.append({
                    "dataset": disp, "file": path,
                    "stage": f"cv_{mname}", "error": str(e)
                })

        # =====================================================
        # 3. SHAP explainability  → plots & CSVs per model
        # =====================================================
        # Tree boosters
        try:
            explain_xgb_dataset(X, y, PREDICTORS_WANTED, disp, OUT_DIR)
        except Exception as e:
            errors.append({"dataset": disp, "file": path, "stage": "shap_XGB", "error": str(e)})

        try:
            explain_gb_dataset(X, y, PREDICTORS_WANTED, disp, OUT_DIR)
        except Exception as e:
            errors.append({"dataset": disp, "file": path, "stage": "shap_GB", "error": str(e)})

        # Other explainable models (Linear, SGD, Bagging, MLP…)
        for mname, model in REG_MODELS:
            if mname not in EXPLAINABLE or mname in {"XGB", "GradientBoost"}:
                continue
            try:
                shap_vals, X_expl, base_val = explain_models_dataset(mname, model, X, y, CV)
                save_shap_outputs(
                    mname, shap_vals, X_expl, base_val,
                    PREDICTORS_WANTED, disp, OUT_DIR
                )
            except Exception as e:
                errors.append({
                    "dataset": disp, "file": path,
                    "stage": f"shap_{mname}", "error": str(e)
                })

    # =====================================================
    # 4. Summaries and logs
    # =====================================================
    master_txt = os.path.join(OUT_DIR, "master_summary.txt")
    with open(master_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines).lstrip("\n"))

    tidy_rows = []
    for block in "".join([s + "\n" for s in summary_lines]).strip().split("\n\n"):
        lines = [l for l in block.split("\n") if l.strip()]
        if not lines:
            continue
        ds_name = lines[0].strip().strip("=").strip()
        for l in lines[1:]:
            parts = l.split()
            if not parts:
                continue
            model = parts[0]
            try:
                rmse = float(parts[1].split("=")[1])
                mae = float(parts[2].split("=")[1])
                pr = float(parts[3].split("=")[1])
                sr = float(parts[4].split("=")[1])
            except Exception:
                rmse = mae = pr = sr = np.nan
            tidy_rows.append({
                "dataset": ds_name, "model": model,
                "rmse": rmse, "mae": mae,
                "pearson_r": pr, "spearman_r": sr
            })

    if tidy_rows:
        pd.DataFrame(tidy_rows).to_csv(
            os.path.join(OUT_DIR, "master_summary.csv"), index=False
        )
    if errors:
        pd.DataFrame(errors).to_csv(
            os.path.join(OUT_DIR, "errors.csv"), index=False
        )

    print(f"\nSaved master summary: {master_txt}")
    if errors:
        print(f"Issues recorded in {os.path.join(OUT_DIR, 'errors.csv')}")


if __name__ == "__main__":
    base = sys.argv[1] if len(sys.argv) > 1 else "."

    # Optional: user-provided hyperparameter summary CSV from reg_best_hparams.py
    # Usage:
    #   python regressionsSHAP.py [base_dir] [best_hparams_summary.csv]
    if len(sys.argv) > 2:
        HPARAMS_CSV = sys.argv[2]
    else:
        # Prompt only if interactive; otherwise default to hard-coded hyperparameters
        try:
            if sys.stdin.isatty():
                p = input("Optional path to best_hparams_summary.csv (press Enter for defaults): ").strip()
                if p:
                    HPARAMS_CSV = p
        except Exception:
            pass

    main(base)
