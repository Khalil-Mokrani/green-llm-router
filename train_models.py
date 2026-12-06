# Owner: Person 2
# Trains the 2 small ML models and saves them with joblib + metrics.json.
#   Direction 1: (strength, query length) -> energy, carbon, water   (regression on log values)
#   Direction 2: (energy, query length)   -> strength                (90th-percentile "best achievable")
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, QuantileRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold

import config as C

# Safety net: Person 1's file must contain "Query Length"; if it is missing, rebuild it from the length category.
def _load_table():
    d = pd.read_csv(C.CLEAN_CSV)
    if C.QUERY_LENGTH not in d.columns:
        d[C.QUERY_LENGTH] = d[C.LENGTH].map({"Short": 300, "Medium": 1000, "Long": 1500, "Extra Long": 2000})
    return d

QUANTILE = 0.9  # direction 2: "best strength achievable" = 90th percentile of strength at that energy

def feats_d1(strength, ql):
    # strength + log(query length)
    return np.column_stack([strength, np.log(ql)])

def feats_d2(energy, ql):
    # log(energy) + log(query length)
    return np.column_stack([np.log(energy), np.log(ql)])

def cv_predict(model, X, y, groups):
    """Out-of-fold predictions, folds grouped by Model (never a random split)."""
    pred = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        m = clone(model).fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    return pred

def main():
    df = _load_table()
    groups = df[C.MODEL].values
    ql = df[C.QUERY_LENGTH].values.astype(float)
    metrics = {"n_rows": int(len(df)), "n_models": int(df[C.MODEL].nunique()), "cv": "GroupKFold(5) by Model"}

    # ---------- Direction 1: strength -> consumption ----------
    X1 = feats_d1(df[C.STRENGTH].values, ql)
    algos1 = {
        "linear_log": LinearRegression(),
        "random_forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=0),
        "gradient_boosting": GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.05, random_state=0),
    }
    metrics["direction1"] = {}
    best_models = {}
    for key, col in [("energy_wh", C.ENERGY), ("carbon_g", C.CARBON), ("water_ml", C.WATER)]:
        y = np.log(df[col].values)           # models learn log(consumption): values span 2 orders of magnitude
        y_raw = df[col].values
        res = {}
        # naive baseline: always predict the mean (computed on the training folds)
        base = np.zeros(len(y))
        for tr, te in GroupKFold(n_splits=5).split(X1, y, groups):
            base[te] = y_raw[tr].mean()
        res["baseline_mean"] = {"MAE": mean_absolute_error(y_raw, base), "R2": r2_score(y_raw, base)}
        for name, algo in algos1.items():
            p = np.exp(cv_predict(algo, X1, y, groups))   # back to real units for MAE / R2
            res[name] = {"MAE": mean_absolute_error(y_raw, p), "R2": r2_score(y_raw, p)}
        best = min(algos1, key=lambda n: res[n]["MAE"])
        res["chosen"] = best
        metrics["direction1"][key] = res
        best_models[key] = clone(algos1[best]).fit(X1, y)   # final fit on all data

    # ---------- Direction 2: energy -> best strength ----------
    X2 = feats_d2(df[C.ENERGY].values, ql)
    y2 = df[C.STRENGTH].values
    algos2 = {
        "linear_quantile_q90": QuantileRegressor(quantile=QUANTILE, alpha=0.0, solver="highs"),
        "gradient_boosting_q90": GradientBoostingRegressor(loss="quantile", alpha=QUANTILE, n_estimators=100,
                                                            max_depth=2, learning_rate=0.05, random_state=0),
    }
    res2 = {}
    base = np.zeros(len(y2))
    for tr, te in GroupKFold(n_splits=5).split(X2, y2, groups):
        base[te] = y2[tr].mean()
    res2["baseline_mean"] = {"MAE": mean_absolute_error(y2, base), "R2": r2_score(y2, base)}
    for name, algo in algos2.items():
        p = cv_predict(algo, X2, y2, groups)
        res2[name] = {"MAE": mean_absolute_error(y2, p), "R2": r2_score(y2, p),
                      "coverage": float(np.mean(y2 <= p))}   # should be close to 0.90
    # choose the one whose coverage is closest to the target quantile
    best2 = min(algos2, key=lambda n: abs(res2[n]["coverage"] - QUANTILE))
    res2["chosen"] = best2
    metrics["direction2"] = res2
    strength_model = clone(algos2[best2]).fit(X2, y2)

    joblib.dump(best_models, "consumption.joblib")
    joblib.dump({"model": strength_model, "min": float(y2.min()), "max": float(y2.max())}, "strength.joblib")
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
