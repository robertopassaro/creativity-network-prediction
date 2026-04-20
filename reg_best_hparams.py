"""
Purpose
-------
Random-search hyperparameter tuning for multiple regression models using 4-fold cross-validation
on several per-builder feature tables.

For each regressor (RF, GB, DT, KNN, MLP, BAG, and optional XGB), the script:
- Samples a fixed number of hyperparameter configurations (ParameterSampler; n_iter depends on model).
- Evaluates each configuration with 4-fold CV using out-of-fold predictions.
- Scores each trial by MAE (primary; lower is better), with Spearman(y, ŷ_oof) as a tie-break (higher is better).
- Selects the best configuration per (regressor × CSV), then keeps the best one per regressor across all CSVs.

-----------------
Input :
  - net_features/<builder>/Spread_<builder>_rXX_net_features.csv
    (feature tables containing structural metrics, alpha_prompt1/2/3, and emotion scores)
Output:
  - results/regression_cv_results/<timestamp>/BestHparams_AllCSVs_parallel/best_hparams_summary.csv
    (one row per regressor with best_csv, MAE, Spearman, and selected hyperparameters)
"""

import os, datetime as dt, warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from numpy.random import RandomState
from joblib import Parallel, delayed

from sklearn.model_selection import KFold, ParameterSampler, cross_val_score, cross_val_predict
from sklearn.metrics import mean_absolute_error, make_scorer
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor, BaggingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor

from tqdm.auto import tqdm
from inspect import signature
from contextlib import contextmanager
import joblib.parallel as joblib_parallel
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# show a progress bar while joblib.Parallel runs.
@contextmanager
def tqdm_joblib(tqdm_object):
    class TqdmBatchCompletionCallback(joblib_parallel.BatchCompletionCallBack):
        def __call__(self, *args, **kwargs):
            tqdm_object.update(n=self.batch_size)
            return super().__call__(*args, **kwargs)
    old_cb = joblib_parallel.BatchCompletionCallBack
    joblib_parallel.BatchCompletionCallBack = TqdmBatchCompletionCallback
    try:
        yield tqdm_object
    finally:
        joblib_parallel.BatchCompletionCallBack = old_cb
        tqdm_object.close()


# Thread caps for reproducibility and to avoid CPU oversubscription.
# Many ML libraries use OpenMP/BLAS threads internally; if joblib also
# parallelizes, you can get (workers × threads) runaway CPU usage.
# Setting these to 1 ensures that parallelism is controlled only by joblib.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

NUM_WORKERS = os.cpu_count() or 8  # n of workers for parallelization

# ---------- Iteration controls ----------
# Iterations are proportional to the logarithm of each model’s hyperparameter search-space size.
# Larger spaces (like XGB) receive more random samples to ensure broad coverage,
# while smaller spaces (like KNN or DT) need fewer trials.
# This balances exploration efficiency and total runtime, yielding about 1,200 total trials across all models.

NITER_BASE = {
    "XGB": 366,
    "BAG": 174,
    "GB": 171,
    "RF": 154,
    "MLP": 227,
    "DT": 116,
    "KNN": 89,
}
NITER_SCALE = 1.0   # e.g., 0.5 halves all trials, for faster tests
NITER_MIN = 5


def NITER(name: str) -> int:
    return max(NITER_MIN, int(NITER_BASE[name] * NITER_SCALE))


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

# ---------- CPU/thread caps (set BEFORE fitting) ----------
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

NUM_WORKERS = min(8, os.cpu_count() or 8)
RANDOM_STATE = 46
rng = RandomState(RANDOM_STATE)
warnings.filterwarnings("ignore")

# ---------- Inputs ----------
CSV_LIST = [
    "net_features/coocc_p_WS2/Spread_coocc_p_WS2_r50_net_features.csv",
    "net_features/coocc_p_WS3/Spread_coocc_p_WS3_r50_net_features.csv",
    "net_features/coocc_p_WS4/Spread_coocc_p_WS4_r50_net_features.csv",
    "net_features/coocc_WS2/Spread_coocc_WS2_r50_net_features.csv",
    "net_features/coocc_WS3/Spread_coocc_WS3_r50_net_features.csv",
    "net_features/coocc_WS4/Spread_coocc_p_WS4_r50_net_features.csv",
    "net_features/TFMN/Spread_TFMN_r50_net_features.csv"
]
TARGET_CANDIDATES = ["rater_mean"]
ID_CANDIDATES = ["ID", "sid", "token", "word", "item"]

scorer_mae = make_scorer(mean_absolute_error, greater_is_better=False)
CV = KFold(n_splits=4, shuffle=True, random_state=46)
cv = CV

OUT_DIR = os.path.join(
    "results/regression_cv_results",
    dt.datetime.now().strftime("%Y%m%d_%H%M%S"),
    "BestHparams_AllCSVs_parallel",
)
os.makedirs(OUT_DIR, exist_ok=True)

# ---------- Optional XGBoost ----------
try:
    from xgboost import XGBRegressor
    HAVE_XGB = True
except Exception:
    HAVE_XGB = False


# ---------- Model spaces  ----------
def build_spaces():
    # hyperparameter space for every model.
    spaces = {}

    if HAVE_XGB:
        spaces["XGB"] = {
            "builder": lambda p: XGBRegressor(
                objective="reg:squarederror",
                tree_method="hist",
                eval_metric="rmse",
                missing=np.nan,
                n_jobs=1,
                random_state=RANDOM_STATE,
                **p,
            ),
            "param_dist": {
                "n_estimators":      [600, 1200, 2000, 3000, 4000],
                "max_depth":         [3, 4, 5, 6, 7],
                "learning_rate":     [0.005, 0.01, 0.02, 0.03, 0.05],
                "subsample":         [0.7, 0.8, 0.9, 1.0],
                "colsample_bytree":  [0.6, 0.7, 0.8, 0.9, 1.0],
                "min_child_weight":  [1, 2, 3, 5, 7],
                "reg_lambda":        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0],
                "reg_alpha":         [0.0, 0.05, 0.1, 0.2, 0.5],
                "gamma":             [0.0, 0.1, 0.3, 0.5],
            },
            "n_iter": NITER("XGB"),
        }

    spaces["RF"] = {
        "builder": lambda p: RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1, **p),
        "param_dist": {
            "n_estimators":    [500, 1000, 2000, 3000],
            "max_depth":       [6, 8, 10, 12, None],
            "min_samples_leaf":[1, 2, 3, 5],
            "max_features":    [0.6, 0.7, 0.8, 0.9, 1.0],
            "bootstrap":       [True],
        },
        "n_iter": NITER("RF"),
    }

    spaces["GB"] = {
        "builder": lambda p: GradientBoostingRegressor(random_state=RANDOM_STATE, **p),
        "param_dist": {
            "n_estimators":    [800, 1200, 1600, 2000],
            "learning_rate":   [0.005, 0.01, 0.02, 0.03],
            "max_depth":       [2, 3, 4, 5],
            "subsample":       [0.7, 0.8, 0.9, 1.0],
            "min_samples_leaf":[2, 3, 5],
        },
        "n_iter": NITER("GB"),
    }

    spaces["DT"] = {
        "builder": lambda p: DecisionTreeRegressor(random_state=RANDOM_STATE, **p),
        "param_dist": {
            "max_depth":        [4, 5, 6, 8, 10, None],
            "min_samples_leaf": [2, 3, 5, 8, 12],
            "min_impurity_decrease": [0.0, 1e-4, 1e-3],
        },
        "n_iter": NITER("DT"),
    }

    spaces["KNN"] = {
        "builder": lambda p: Pipeline([
            ("scaler", StandardScaler()),
            ("est", KNeighborsRegressor(**p)),
        ]),
        "param_dist": {
            "n_neighbors": [2, 3, 4, 5, 7, 9, 11, 15],
            "weights": ["uniform", "distance"],
            "p": [1, 2],
        },
        "n_iter": NITER("KNN"),
    }

    spaces["MLP"] = {
        "builder": lambda p: Pipeline([
            ("scaler", StandardScaler()),
            ("est", MLPRegressor(
                random_state=RANDOM_STATE, max_iter=4000, early_stopping=True, **p
            )),
        ]),
        "param_dist": {
            "hidden_layer_sizes": [
                (32,), (64,), (128,), (256,),
                (32, 16), (64, 32), (128, 64), (256, 128),
                (64, 32, 16), (128, 64, 32), (256, 128, 64)
            ],
            "alpha": [1e-6, 3e-6, 1e-5, 3e-5, 6.6e-5, 1e-4, 3e-4, 1e-3, 1e-2],
            "learning_rate_init": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
            "activation": ["relu", "tanh"],
            "solver": ["adam"],
            "learning_rate": ["constant", "adaptive"],
            "batch_size": ["auto", 64, 128],
        },
        "n_iter": NITER("MLP"),
    }

    def build_bag(p):
        base_params = {k.replace("base_", ""): v for k, v in p.items() if k.startswith("base_")}
        base = DecisionTreeRegressor(random_state=RANDOM_STATE, **base_params)
        bag_params = {k: v for k, v in p.items() if not k.startswith("base_")}

        if "estimator" in signature(BaggingRegressor).parameters:
            return BaggingRegressor(estimator=base, random_state=RANDOM_STATE, n_jobs=1, **bag_params)
        else:
            return BaggingRegressor(base_estimator=base, random_state=RANDOM_STATE, n_jobs=1, **bag_params)

    spaces["BAG"] = {
        "builder": build_bag,
        "param_dist": {
            "n_estimators":          [200, 400, 800],
            "max_samples":           [0.6, 0.8, 1.0],
            "max_features":          [0.6, 0.8, 1.0],
            "bootstrap":             [True],
            "bootstrap_features":    [False, True],
            "base_max_depth":        [6, 8, 10, 12],
            "base_min_samples_leaf": [1, 2, 3, 5],
        },
        "n_iter": NITER("BAG"),
    }

    return spaces


SPACES = build_spaces()

"""
--- run only selected models (for quick tests) ---
SPACES = {k: v for k, v in SPACES.items() if k in {"MLP"}} ---> select the model to test
"""


# ---------- Data load/clean ----------
def load_and_clean(csv_path, predictors=PREDICTORS_WANTED, target_candidates=TARGET_CANDIDATES):
    df = pd.read_csv(csv_path)
    # drop rows flagged as unusable
    if "alpha_reason" in df.columns:
        df["alpha_reason"] = df["alpha_reason"].astype(str).str.strip().str.lower ()
        df = df[~df["alpha_reason"].astype(str).str.startswith("seed_issue", na=False)]

    # target
    target = next((c for c in target_candidates if c in df.columns), None)
    if target is None:
        raise ValueError(f"{csv_path}: missing target among {target_candidates}")
    df[target] = pd.to_numeric(df[target], errors="coerce")

    # predictors
    missing = [c for c in predictors if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_path}: missing predictors {missing}")
    df[predictors] = df[predictors].apply(pd.to_numeric, errors="coerce")

    # clean
    cols = predictors + [target]
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=cols)

    if df.empty:
        raise ValueError(f"{csv_path}: no usable rows after filtering and cleaning")

    X = df[predictors].to_numpy(dtype=np.float32)
    y = df[target].to_numpy(dtype=np.float32)
    return X, y, df, target, predictors


# ---------- Eval helpers ----------
def try_eval(builder, params, X, y, splits):
    try:
        # one OOF pass reused for MAE and Spearman
        oof_pred = np.empty_like(y, dtype=np.float32)
        abs_err_sum = 0.0
        n_total = 0

        for train_idx, test_idx in splits:
            Xtr, Xte = X[train_idx], X[test_idx]
            ytr, yte = y[train_idx], y[test_idx]

            m = builder(params)
            m.fit(Xtr, ytr)
            yhat = m.predict(Xte).astype(np.float32)

            oof_pred[test_idx] = yhat
            abs_err_sum += np.abs(yhat - yte).sum()
            n_total += len(test_idx)

        mae = float(abs_err_sum / n_total)
        sr = float(spearmanr(y, oof_pred)[0])
        return {"params": params, "mae": mae, "spearman": sr}
    except Exception:
        return None


# ---------- Main search ----------
best_per_regressor = {}  # reg -> dict(params, csv, mae, spearman)

for reg_name, spec in SPACES.items():
    builder = spec["builder"]
    param_dist = spec["param_dist"]
    n_iter = spec["n_iter"]
    samples = list(ParameterSampler(param_dist, n_iter=n_iter, random_state=rng))

    reg_best = {"params": None, "csv": None, "mae": np.inf, "spearman": -np.inf}

    for csv_path in CSV_LIST:
        try:
            X, y, df, target, predictors = load_and_clean(csv_path)
        except Exception as e:
            print(f"Skip {csv_path}: {e}")
            continue

        splits = list(cv.split(X, y))

        # parallel over trials for this (regressor, csv)
        print(f"→ {reg_name} on {os.path.basename(csv_path)} | {len(samples)} trials")
        with tqdm_joblib(
                tqdm(total=len(samples),
                      desc=f"{reg_name} | {os.path.basename(csv_path)}",
                      leave=False, unit="trial")
        ):
            results = Parallel(n_jobs=NUM_WORKERS, backend="loky")(
                delayed(try_eval)(builder, p, X, y, splits) for p in samples
            )
        results = [r for r in results if r is not None]
        if not results:
            continue

        results.sort(key=lambda r: (r["mae"], -r["spearman"]))
        csv_best = results[0]

        key_csv = (csv_best["mae"], -csv_best["spearman"])
        key_reg = (reg_best["mae"], -reg_best["spearman"])
        if key_csv < key_reg:
            reg_best = {
                "params": csv_best["params"],
                "csv": csv_path,
                "mae": csv_best["mae"],
                "spearman": csv_best["spearman"],
            }

    best_per_regressor[reg_name] = reg_best


# ---------- Report ----------
summary_rows = []
print("\n=========== BEST HYPERPARAMETERS PER REGRESSOR (MAE min, Spearman tie-break) ===========")
for name, info in best_per_regressor.items():
    if info["params"] is None:
        print(f"{name}: no valid configuration.")
        continue
    print(f"\n{name}")
    print(f"  hyperparameters: {info['params']}")
    print(f"  best CSV: {info['csv']}")
    print(f"  MAE: {info['mae']:.6f}")
    print(f"  Spearman: {info['spearman']:.6f}")
    summary_rows.append({
        "regressor": name,
        "best_csv": info["csv"],
        "mae": info["mae"],
        "spearman": info["spearman"],
        **{f"param__{k}": v for k, v in info["params"].items()}
    })

overall = sorted(
    [(n, d) for n, d in best_per_regressor.items() if d["params"] is not None],
    key=lambda x: (x[1]["mae"], -x[1]["spearman"])
)
if overall:
    n, d = overall[0]
    print("\n================ SINGLE BEST OVERALL =================")
    print(f"Regressor: {n}")
    print(f"CSV: {d['csv']}")
    print(f"Params: {d['params']}")
    print(f"MAE: {d['mae']:.6f} | Spearman: {d['spearman']:.6f}")
else:
    print("\nNo valid models.")

# save summary
if summary_rows:
    pd.DataFrame(summary_rows).to_csv(os.path.join(OUT_DIR, "best_hparams_summary.csv"), index=False)
    print(f"\nSummary saved to: {os.path.join(OUT_DIR, 'best_hparams_summary.csv')}")