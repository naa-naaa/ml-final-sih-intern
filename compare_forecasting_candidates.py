"""
Compare two additional global forecasting candidates on the existing
chronological TRAIN/VALIDATION splits:

  1. LightGBM Regressor
  2. HistGradientBoosting Regressor

Also reports persistence on the exact same validation rows.
Does not load or evaluate TEST data.

Install:
    pip install lightgbm scikit-learn joblib

Reads existing split Parquet and writes new model/report files.
Refuses to overwrite existing outputs.
"""

from pathlib import Path
import json
import sys

import duckdb
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "data" / "processed" / "cgwb_ggz_pipeline"
SOURCE = DIR / "cgwb_ggz_forecasting_splits.parquet"
MODEL_DIR = DIR / "candidate_models"

FEATURES = [
    "groundwater_level_m", "gw_lag_1d", "gw_lag_7d",
    "gw_lag_14d", "gw_lag_30d", "gw_lag_60d",
    "gw_rolling_mean_7d", "gw_rolling_mean_30d",
    "gw_rolling_std_30d", "gw_rolling_mean_60d",
    "month", "day_of_year", "seasonal_sin", "seasonal_cos",
]
TARGETS = {"7d": "target_7d", "30d": "target_30d", "90d": "target_90d"}


def score(y, pred):
    err = pred - y
    return {
        "n": int(len(y)),
        "mae_m": float(mean_absolute_error(y, pred)),
        "rmse_m": float(np.sqrt(mean_squared_error(y, pred))),
        "r2": float(r2_score(y, pred)),
        "bias_m": float(np.mean(err)),
    }


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    outputs = [
        MODEL_DIR / f"lightgbm_{h}.joblib" for h in TARGETS
    ] + [
        MODEL_DIR / f"hist_gradient_boosting_{h}.joblib" for h in TARGETS
    ] + [
        DIR / "candidate_validation_metrics.csv",
        DIR / "candidate_validation_report.json",
    ]
    existing = [str(p) for p in outputs if p.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing outputs:\n" + "\n".join(existing)
        )

    con = duckdb.connect()
    try:
        cols = ", ".join(f'"{x}"' for x in FEATURES + list(TARGETS.values()))
        df = con.execute(f"""
            SELECT data_split, {cols}
            FROM read_parquet(?)
            WHERE data_split IN ('train', 'validation')
        """, [str(SOURCE)]).fetchdf()
    finally:
        con.close()

    train = df[df.data_split == "train"]
    valid = df[df.data_split == "validation"]
    Xtr_all = train[FEATURES].replace([np.inf, -np.inf], np.nan)
    Xva_all = valid[FEATURES].replace([np.inf, -np.inf], np.nan)

    records = []
    for horizon, target in TARGETS.items():
        print(f"\n=== {horizon} forecasting ===", flush=True)
        tr_mask = train[target].notna() & train["groundwater_level_m"].notna()
        va_mask = valid[target].notna() & valid["groundwater_level_m"].notna()

        Xtr = Xtr_all.loc[tr_mask]
        ytr = train.loc[tr_mask, target].astype(float)
        Xva = Xva_all.loc[va_mask]
        yva = valid.loc[va_mask, target].astype(float)

        persistence = Xva["groundwater_level_m"].to_numpy(dtype=float)
        p_score = score(yva.to_numpy(), persistence)
        records.append({"horizon": horizon, "model": "persistence", **p_score})

        # LightGBM: efficient histogram-based boosting for large tabular data.
        print("Training LightGBM...", flush=True)
        lgbm = LGBMRegressor(
            objective="regression",
            n_estimators=1500,
            learning_rate=0.035,
            num_leaves=31,
            max_depth=-1,
            min_child_samples=100,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            random_state=42,
            n_jobs=4,
            verbosity=-1,
        )
        lgbm.fit(
            Xtr, ytr,
            eval_set=[(Xva, yva)],
            eval_metric="l1",
            callbacks=[early_stopping(50, verbose=False), log_evaluation(0)]
        )
        pred = lgbm.predict(Xva)
        l_score = score(yva.to_numpy(), pred)
        l_path = MODEL_DIR / f"lightgbm_{horizon}.joblib"
        joblib.dump(lgbm, l_path)
        records.append({"horizon": horizon, "model": "lightgbm", **l_score})
        print(
            f"LightGBM MAE={l_score['mae_m']:.4f} m | "
            f"RMSE={l_score['rmse_m']:.4f} m | R2={l_score['r2']:.5f} | "
            f"bias={l_score['bias_m']:.4f} m | best_iteration={lgbm.best_iteration_}",
            flush=True
        )

        # sklearn histogram gradient boosting; fixed iterations, no random
        # internal early-stopping split, preserving temporal validation discipline.
        print("Training HistGradientBoosting...", flush=True)
        hgb = HistGradientBoostingRegressor(
            loss="squared_error",
            learning_rate=0.06,
            max_iter=300,
            max_leaf_nodes=31,
            min_samples_leaf=100,
            l2_regularization=2.0,
            early_stopping=False,
            random_state=42,
        )
        hgb.fit(Xtr, ytr)
        pred_h = hgb.predict(Xva)
        h_score = score(yva.to_numpy(), pred_h)
        h_path = MODEL_DIR / f"hist_gradient_boosting_{horizon}.joblib"
        joblib.dump(hgb, h_path)
        records.append({"horizon": horizon, "model": "hist_gradient_boosting", **h_score})
        print(
            f"HistGradientBoosting MAE={h_score['mae_m']:.4f} m | "
            f"RMSE={h_score['rmse_m']:.4f} m | R2={h_score['r2']:.5f} | "
            f"bias={h_score['bias_m']:.4f} m",
            flush=True
        )

    result = pd.DataFrame(records)
    result.to_csv(DIR / "candidate_validation_metrics.csv", index=False)

    report = {
        "training_split": "train",
        "evaluation_split": "validation",
        "test_split_used": False,
        "features": FEATURES,
        "models": ["LightGBM", "HistGradientBoosting", "Persistence"],
        "missing_features": "Native NaN handling; no imputation fitted on validation/test.",
        "metrics": records,
        "interpretation": "Compare MAE/RMSE/bias per horizon. Keep persistence if candidates do not improve it. Test remains untouched."
    }
    (DIR / "candidate_validation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print("\nCandidate comparison complete. Test split was not used.")
    print(result.to_string(index=False))
    print(f"\nMetrics: {DIR / 'candidate_validation_metrics.csv'}")
    print(f"Report: {DIR / 'candidate_validation_report.json'}")
    print(f"Models: {MODEL_DIR}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise
