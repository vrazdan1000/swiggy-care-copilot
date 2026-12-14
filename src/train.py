"""Part B - split, baselines, ensembles, tuning, threshold cost, interpretation, fairness, versioning.

Run from the repository root (after python -m src.segments):  python -m src.train
Writes models/model_v1.pkl, models/model_v2.pkl, models/model_registry.md,
models/train_results.json and docs/modelling_report.md.
"""
from __future__ import annotations

import datetime as dt
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.features import model_matrix
from src.segments import FINAL_K, ORDERS_MODEL

SEED = 42
TARGET = "refund_requested"
TUNING_SCORING = "average_precision"
THRESHOLDS = [0.2, 0.3, 0.4, 0.5]
COST_FP, COST_FN = 15, 120          # INR
RESULTS_PATH = os.path.join("models", "train_results.json")
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


# ------------------------------------------------------------------ data split
def load_split():
    df = pd.read_csv(ORDERS_MODEL)
    X = model_matrix(df, FINAL_K)
    y = df[TARGET].astype(int)
    X_tr, X_te, y_tr, y_te, idx_tr, idx_te = train_test_split(
        X, y, df.index, test_size=0.2, random_state=SEED, stratify=y)
    return df, X_tr, X_te, y_tr, y_te, idx_tr, idx_te


# --------------------------------------------------------------------- models
def make_models() -> dict:
    return {
        "Logistic regression": Pipeline([("scaler", StandardScaler()),
                                         ("clf", LogisticRegression(max_iter=5000, random_state=SEED))]),
        "Random forest": Pipeline([("clf", RandomForestClassifier(n_estimators=300, oob_score=True,
                                                                  random_state=SEED, n_jobs=2))]),
        "XGBoost": Pipeline([("clf", XGBClassifier(random_state=SEED, eval_metric="logloss", n_jobs=2))]),
    }


def test_metrics(model, X_te, y_te, threshold: float = 0.5) -> dict:
    p = model.predict_proba(X_te)[:, 1]
    yhat = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, yhat, labels=[0, 1]).ravel()
    return {"precision": precision_score(y_te, yhat, zero_division=0), "recall": recall_score(y_te, yhat),
            "f1": f1_score(y_te, yhat), "roc_auc": roc_auc_score(y_te, p),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def threshold_table(p, y_te) -> pd.DataFrame:
    rows = []
    for t in THRESHOLDS:
        yhat = (p >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_te, yhat, labels=[0, 1]).ravel()
        rows.append({"threshold": t, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                     "precision": precision_score(y_te, yhat, zero_division=0),
                     "recall": recall_score(y_te, yhat), "F1": f1_score(y_te, yhat),
                     "cost_INR": int(COST_FP * fp + COST_FN * fn)})
    return pd.DataFrame(rows)


def fairness_table(p, y_te, groups: pd.Series, threshold: float) -> pd.DataFrame:
    rows = []
    for g in ["Metro", "Tier-2"]:
        m = (groups == g).to_numpy()
        yt, yhat = y_te.to_numpy()[m], (p[m] >= threshold).astype(int)
        rows.append({"group": g, "test orders": int(m.sum()), "actual refunds": int(yt.sum()),
                     "predicted risky": int(yhat.sum()), "share predicted risky": yhat.mean(),
                     "recall": recall_score(yt, yhat), "precision": precision_score(yt, yhat, zero_division=0)})
    return pd.DataFrame(rows).set_index("group")


def main() -> dict:
    df, X_tr, X_te, y_tr, y_te, idx_tr, idx_te = load_split()
    R: dict = {"n_features": X_tr.shape[1], "features": list(X_tr.columns)}
    R["split"] = {"train": {"rows": len(y_tr), "no_refund": int((y_tr == 0).sum()), "refund": int(y_tr.sum())},
                  "test": {"rows": len(y_te), "no_refund": int((y_te == 0).sum()), "refund": int(y_te.sum())}}
    R["always_no_accuracy"] = accuracy_score(y_te, np.zeros_like(y_te))

    # ---- untuned models: test metrics, CV ROC AUC, training ROC AUC
    models, R["models"] = make_models(), {}
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        cv_auc = cross_val_score(clone(m), X_tr, y_tr, cv=CV, scoring="roc_auc", n_jobs=1)
        cv_ap = cross_val_score(clone(m), X_tr, y_tr, cv=CV, scoring=TUNING_SCORING, n_jobs=1)
        R["models"][name] = {**test_metrics(m, X_te, y_te),
                             "cv_auc_mean": cv_auc.mean(), "cv_auc_std": cv_auc.std(),
                             "cv_ap_mean": cv_ap.mean(),
                             "train_ap": average_precision_score(y_tr, m.predict_proba(X_tr)[:, 1]),
                             "train_auc": roc_auc_score(y_tr, m.predict_proba(X_tr)[:, 1])}
        print(name, {k: round(v, 4) for k, v in R["models"][name].items()})
    R["rf_oob_score"] = models["Random forest"].named_steps["clf"].oob_score_

    # ---- tuning
    rf_grid = {"clf__max_depth": [4, 8, None], "clf__min_samples_leaf": [1, 5, 20],
               "clf__max_features": ["sqrt", 0.5]}
    gs = GridSearchCV(Pipeline([("clf", RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=2))]),
                      rf_grid, scoring=TUNING_SCORING, cv=CV, n_jobs=1).fit(X_tr, y_tr)
    xgb_space = {"clf__n_estimators": [100, 200, 300, 500], "clf__max_depth": [2, 3, 4, 5, 6],
                 "clf__learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2], "clf__subsample": [0.6, 0.8, 1.0],
                 "clf__colsample_bytree": [0.6, 0.8, 1.0], "clf__min_child_weight": [1, 3, 5, 10],
                 "clf__reg_lambda": [0.5, 1, 5, 10]}
    N_ITER = 25
    rs = RandomizedSearchCV(Pipeline([("clf", XGBClassifier(random_state=SEED, eval_metric="logloss", n_jobs=2))]),
                            xgb_space, n_iter=N_ITER, scoring=TUNING_SCORING, cv=CV, random_state=SEED,
                            n_jobs=1).fit(X_tr, y_tr)
    n_grid = int(np.prod([len(v) for v in rf_grid.values()]))
    n_space = int(np.prod([len(v) for v in xgb_space.values()]))
    R["tuning"] = {
        "Tuned random forest (GridSearchCV)": {"combinations": n_grid, "fits": n_grid * 5,
                                               "best_params": {k.replace("clf__", ""): v for k, v in gs.best_params_.items()},
                                               "cv_score": gs.best_score_, **test_metrics(gs.best_estimator_, X_te, y_te),
                                               "train_ap": average_precision_score(y_tr, gs.best_estimator_.predict_proba(X_tr)[:, 1])},
        "Tuned XGBoost (RandomizedSearchCV)": {"combinations": N_ITER, "fits": N_ITER * 5, "space_size": n_space,
                                               "best_params": {k.replace("clf__", ""): v for k, v in rs.best_params_.items()},
                                               "cv_score": rs.best_score_, **test_metrics(rs.best_estimator_, X_te, y_te),
                                               "train_ap": average_precision_score(y_tr, rs.best_estimator_.predict_proba(X_tr)[:, 1])},
    }
    for k, v in R["tuning"].items():
        print(k, v)

    # ---- champion = the tuned model with the higher cross-validated score (average precision).
    # Untuned models' CV average precision is also recorded so the report can compare honestly.
    cands = {"Tuned random forest (GridSearchCV)": (gs.best_estimator_, gs.best_score_),
             "Tuned XGBoost (RandomizedSearchCV)": (rs.best_estimator_, rs.best_score_)}
    R["cv_ap_candidates"] = {**{f"{n} (untuned)": R["models"][n]["cv_ap_mean"] for n in models},
                             **{k: v[1] for k, v in cands.items()}}
    champ_name = max(cands, key=lambda k: cands[k][1])
    champion = cands[champ_name][0]
    R["champion"] = champ_name
    print("champion", champ_name, R["cv_ap_candidates"])

    # ---- v1: best untuned baseline by CV ROC AUC
    v1_name = max(models, key=lambda n: R["models"][n]["cv_auc_mean"])
    R["v1"] = v1_name

    # ---- threshold / cost table on the test set
    p_te = champion.predict_proba(X_te)[:, 1]
    tt = threshold_table(p_te, y_te)
    R["threshold_table"] = tt.to_dict(orient="records")
    best_t = float(tt.loc[tt["cost_INR"].idxmin(), "threshold"])
    R["cheapest_threshold"] = best_t
    print(tt.to_string(index=False))

    # ---- L1 / L2 logistic regression
    l2 = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(l1_ratio=0, C=0.1, solver="liblinear",
                                                                            max_iter=5000, random_state=SEED))]).fit(X_tr, y_tr)
    l1 = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(l1_ratio=1, C=0.1, solver="liblinear",
                                                                            max_iter=5000, random_state=SEED))]).fit(X_tr, y_tr)
    c2, c1 = l2.named_steps["clf"].coef_[0], l1.named_steps["clf"].coef_[0]
    R["l1_l2"] = {"C": 0.1, "solver": "liblinear", "n_coef": len(c1), "l2_zero": int((c2 == 0).sum()),
                  "l1_zero": int((c1 == 0).sum()), "l1_removed": [f for f, c in zip(X_tr.columns, c1) if c == 0],
                  "l2_test_auc": roc_auc_score(y_te, l2.predict_proba(X_te)[:, 1]),
                  "l1_test_auc": roc_auc_score(y_te, l1.predict_proba(X_te)[:, 1]),
                  "l1_top": sorted(((f, float(c)) for f, c in zip(X_tr.columns, c1) if c != 0),
                                   key=lambda t: -abs(t[1]))[:8]}

    # ---- impurity and permutation importance (untuned random forest)
    rf = models["Random forest"]
    imp = pd.Series(rf.named_steps["clf"].feature_importances_, index=X_tr.columns).sort_values(ascending=False)
    top10 = imp.head(10)
    perm = permutation_importance(rf, X_te, y_te, scoring="roc_auc", n_repeats=10, random_state=SEED, n_jobs=1)
    perm_s = pd.Series(perm.importances_mean, index=X_tr.columns)
    perm_sd = pd.Series(perm.importances_std, index=X_tr.columns)
    R["importance"] = [{"feature": f, "impurity": float(top10[f]), "perm_mean": float(perm_s[f]),
                       "perm_std": float(perm_sd[f])} for f in top10.index]

    # ---- fairness (champion at the cheapest threshold)
    groups = df.loc[idx_te, "city_tier_Metro"].map({1: "Metro", 0: "Tier-2"}).reset_index(drop=True)
    ft = fairness_table(p_te, y_te.reset_index(drop=True), groups, best_t)
    R["fairness"] = ft.reset_index().to_dict(orient="records")
    print(ft.to_string())

    # ---- versioning
    today = dt.date.today().isoformat()
    joblib.dump(models[v1_name], os.path.join("models", "model_v1.pkl"))
    joblib.dump(champion, os.path.join("models", "model_v2.pkl"))
    R["registry"] = {
        "v1": {"file": "models/model_v1.pkl", "model": v1_name + " (untuned)", "params": _key_params(models[v1_name]),
               "test_auc": R["models"][v1_name]["roc_auc"], "test_f1": R["models"][v1_name]["f1"], "date": today},
        "v2": {"file": "models/model_v2.pkl", "model": champ_name, "params": _key_params(champion),
               "test_auc": roc_auc_score(y_te, p_te), "test_f1": test_metrics(champion, X_te, y_te)["f1"],
               "test_f1_at_threshold": float(tt.loc[tt["threshold"] == best_t, "F1"].iloc[0]),
               "threshold": best_t, "date": today},
    }
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(R, f, indent=2, default=_json_default)

    from src.predict import RISK_THRESHOLD
    if abs(RISK_THRESHOLD - best_t) > 1e-12:
        print(f"WARNING: src/predict.py RISK_THRESHOLD={RISK_THRESHOLD} but the cheapest threshold is {best_t}")
    from src.report_b import write_modelling_report, write_registry
    write_modelling_report(R)
    write_registry(R)
    return R


def _key_params(pipe) -> str:
    clf = pipe.named_steps["clf"]
    keys = {"LogisticRegression": ["C", "l1_ratio", "solver", "max_iter"],
            "RandomForestClassifier": ["n_estimators", "max_depth", "min_samples_leaf", "max_features"],
            "XGBClassifier": ["n_estimators", "max_depth", "learning_rate", "subsample", "colsample_bytree",
                              "min_child_weight", "reg_lambda"]}[type(clf).__name__]
    p = clf.get_params()
    return ", ".join(f"{k}={p[k]}" for k in keys)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return str(o)


if __name__ == "__main__":
    main()
