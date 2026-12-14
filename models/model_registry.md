# Model registry

| version | file name | training data file | model type | key hyperparameters | test ROC AUC | test F1 (threshold 0.5) | date |
|---|---|---|---|---|---|---|---|
| v1 | `models/model_v1.pkl` | `data/processed/orders_model.csv` (80 percent stratified train part, random_state=42) | Logistic regression (untuned) | C=1.0, l1_ratio=0.0, solver=lbfgs, max_iter=5000 | 0.7934 | 0.3429 | 2026-12-14 |
| v2 | `models/model_v2.pkl` | `data/processed/orders_model.csv` (80 percent stratified train part, random_state=42) | Tuned XGBoost (RandomizedSearchCV) | n_estimators=200, max_depth=2, learning_rate=0.05, subsample=1.0, colsample_bytree=1.0, min_child_weight=5, reg_lambda=5 | 0.7875 | 0.3301 | 2026-12-14 |

v2 is the model in use (`/health` reports it). At its operating threshold `RISK_THRESHOLD = 0.2` its test F1 is 0.3918.
Metrics come from `docs/modelling_report.md` (sections 3 to 6). Both files are scikit-learn `Pipeline` objects; load them with `src.predict.load_model("v1")` or `load_model("v2")`.
