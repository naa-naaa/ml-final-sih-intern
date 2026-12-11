"""
AquaViz — Final Recharge Model Training and Unseen-Station Validation
Script 2 of 2.

Primary dataset:
  data/processed/aquaviz_recharge_ml_v3_leakage_free/
      aquaviz_recharge_leakage_free_tier_a.parquet

Tier B is deliberately not used.

Validation:
  Repeated GroupShuffleSplit by station (default 5 repeats, 20% stations held out).
  Each outer split tests stations not present in that split's training data.
  Optional Optuna tuning of HistGradientBoosting happens ONLY inside each
  outer training partition using GroupKFold, avoiding outer-test leakage.

Models:
  Dummy median, Dummy mean, Random Forest, Extra Trees,
  HistGradientBoosting, ANN/MLP.

Target interpretation:
  The target is a historical-only recession-corrected WTF/Sy scenario.
  It is NOT independently measured recharge. Metrics describe agreement with
  this provisional target, not physical recharge accuracy.

Run from the aquaviz-ml project root:
  python aquaviz_train_final_recharge_models.py

Optuna is optional. If it is not installed, the script runs the fixed
HistGradientBoosting configuration and reports that tuning was skipped.
"""

from pathlib import Path
import json
import warnings
import sys

import numpy as np
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path.cwd()
DATA_DIR = ROOT / "data/processed/aquaviz_recharge_ml_v3_leakage_free"
DATA_PATH = DATA_DIR / "aquaviz_recharge_leakage_free_tier_a.parquet"
REPORT_PATH = DATA_DIR / "aquaviz_recharge_leakage_free_report.json"

OUT = ROOT / "data/processed/aquaviz_recharge_ml_v3_training"
METRICS_CSV = OUT / "repeated_unseen_station_validation.csv"
SUMMARY_CSV = OUT / "model_validation_summary.csv"
PREDICTIONS_CSV = OUT / "out_of_station_predictions.csv"
REPORT_JSON = OUT / "training_validation_report.json"
MODEL_PATH = OUT / "aquaviz_provisional_recharge_model.joblib"

TARGET = "target_recharge_mm"
GROUP = "station_code"

NUMERIC_FEATURES = [
    "cutoff_month_num",
    "cutoff_month_sin",
    "cutoff_month_cos",
    "latest_feature_age_days",
    "gw_observed_days_30d",
    "gw_mean_3d",
    "gw_mean_7d",
    "gw_std_7d",
    "gw_min_7d",
    "gw_max_7d",
    "gw_count_7d",
    "gw_mean_15d",
    "gw_mean_30d",
    "gw_std_30d",
    "gw_min_30d",
    "gw_max_30d",
    "rain_sum_3d",
    "rain_sum_7d",
    "rain_sum_15d",
    "rain_sum_30d",
    "rain_count_7d",
    "rain_count_30d",
    "et_mean_7d",
    "et_mean_30d",
    "et_count_7d",
    "et_count_30d",
]

CATEGORICAL_FEATURES = [
    "wellAquiferType",
    "well_type",
    "aquifer_type",
    "principal_aquifer_group",
    "major_aquifer_subclass",
    "geological_age",
    "classification_status",
]

# Five repeats keeps runtime reasonable while giving a first estimate of
# variability across unseen station groups. Increase only after this run.
N_REPEATS = 5
TEST_STATION_FRACTION = 0.20
RANDOM_SEED = 2026

# Optuna tuning is nested inside each outer training split.
OPTUNA_TRIALS_PER_SPLIT = 8
INNER_CV_SPLITS = 3

# A final model is saved only if a non-baseline model beats DummyMedian by
# at least this fraction in mean station-balanced RMSE AND has positive
# mean split-level R2. This is a conservative deployment gate, not a
# guarantee of real-world accuracy.
MIN_RMSE_IMPROVEMENT = 0.05


def make_one_hot_encoder(dense=False):
    # sklearn renamed sparse -> sparse_output in newer versions.
    try:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=not dense,
            min_frequency=2,
        )
    except TypeError:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse=not dense,
            min_frequency=2,
        )


def make_preprocessor(numeric_features, categorical_features, scale_numeric=False):
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipe = Pipeline(numeric_steps)
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", make_one_hot_encoder(dense=False)),
    ])

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipe, numeric_features),
            ("categorical", categorical_pipe, categorical_features),
        ],
        remainder="drop",
    )


def make_hgb_preprocessor(numeric_features, categorical_features):
    # HistGradientBoosting requires dense input.
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", make_one_hot_encoder(dense=True)),
    ])
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipe, numeric_features),
            ("categorical", categorical_pipe, categorical_features),
        ],
        remainder="drop",
    )


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def station_balanced_errors(y_true, y_pred, groups):
    temp = pd.DataFrame({
        "actual": np.asarray(y_true, dtype=float),
        "predicted": np.asarray(y_pred, dtype=float),
        "station": np.asarray(groups).astype(str),
    })
    station_metrics = []
    for station, part in temp.groupby("station"):
        station_metrics.append({
            "station": station,
            "rmse": rmse(part["actual"], part["predicted"]),
            "mae": mean_absolute_error(part["actual"], part["predicted"]),
            "rows": int(len(part)),
        })
    if not station_metrics:
        return np.nan, np.nan, []
    return (
        float(np.mean([x["rmse"] for x in station_metrics])),
        float(np.mean([x["mae"] for x in station_metrics])),
        station_metrics,
    )


def pbias_percent(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denominator = np.sum(y_true)
    if abs(denominator) < 1e-12:
        return np.nan
    # Positive PBIAS means under-prediction using hydrology convention.
    return float(100.0 * np.sum(y_true - y_pred) / denominator)


def nse_score(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denominator = np.sum((y_true - np.mean(y_true)) ** 2)
    if denominator < 1e-12:
        return np.nan
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / denominator)


def evaluate(y_true, y_pred, groups):
    sb_rmse, sb_mae, station_rows = station_balanced_errors(
        y_true, y_pred, groups
    )
    return {
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else np.nan,
        "rmse": rmse(y_true, y_pred),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "station_balanced_rmse": sb_rmse,
        "station_balanced_mae": sb_mae,
        "nse": nse_score(y_true, y_pred),
        "pbias_percent": pbias_percent(y_true, y_pred),
        "test_rows": int(len(y_true)),
        "test_stations": int(pd.Series(groups).nunique()),
        "station_metrics": station_rows,
    }


def build_model(model_name, numeric_features, categorical_features, params=None):
    params = params or {}

    if model_name in ("DummyMedian", "DummyMean"):
        strategy = "median" if model_name == "DummyMedian" else "mean"
        return DummyRegressor(strategy=strategy)

    if model_name == "RandomForest":
        estimator = RandomForestRegressor(
            n_estimators=350,
            max_features=0.8,
            min_samples_leaf=2,
            max_depth=None,
            n_jobs=-1,
            random_state=RANDOM_SEED,
        )
        prep = make_preprocessor(numeric_features, categorical_features)
    elif model_name == "ExtraTrees":
        estimator = ExtraTreesRegressor(
            n_estimators=350,
            max_features=0.8,
            min_samples_leaf=2,
            max_depth=None,
            n_jobs=-1,
            random_state=RANDOM_SEED,
        )
        prep = make_preprocessor(numeric_features, categorical_features)
    elif model_name == "HistGradientBoosting":
        estimator = HistGradientBoostingRegressor(
            max_iter=int(params.get("max_iter", 150)),
            learning_rate=float(params.get("learning_rate", 0.05)),
            max_leaf_nodes=int(params.get("max_leaf_nodes", 15)),
            l2_regularization=float(params.get("l2_regularization", 1.0)),
            min_samples_leaf=int(params.get("min_samples_leaf", 20)),
            early_stopping=False,
            random_state=RANDOM_SEED,
        )
        prep = make_hgb_preprocessor(numeric_features, categorical_features)
    elif model_name == "ANN_MLP":
        estimator = MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            alpha=0.01,
            learning_rate_init=0.001,
            max_iter=600,
            early_stopping=False,
            random_state=RANDOM_SEED,
        )
        prep = make_preprocessor(
            numeric_features, categorical_features, scale_numeric=True
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return Pipeline([("preprocess", prep), ("model", estimator)])


def tune_hgb_with_optuna(X, y, groups, numeric_features, categorical_features):
    try:
        import optuna
    except ImportError:
        return None, "Optuna is not installed; using fixed HGB settings."

    unique_groups = pd.Series(groups).nunique()
    n_splits = min(INNER_CV_SPLITS, unique_groups)
    if n_splits < 2:
        return None, "Too few training stations for inner grouped tuning."

    cv = GroupKFold(n_splits=n_splits)

    def objective(trial):
        params = {
            "max_iter": trial.suggest_int("max_iter", 80, 260, step=30),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.015, 0.12, log=True
            ),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 7, 25),
            "l2_regularization": trial.suggest_float(
                "l2_regularization", 0.01, 10.0, log=True
            ),
            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf", 10, 40, step=5
            ),
        }
        fold_scores = []
        for tr_idx, va_idx in cv.split(X, y, groups):
            model = build_model(
                "HistGradientBoosting",
                numeric_features,
                categorical_features,
                params,
            )
            model.fit(X.iloc[tr_idx], y.iloc[tr_idx])
            pred = model.predict(X.iloc[va_idx])
            fold_scores.append(rmse(y.iloc[va_idx], pred))
        return float(np.mean(fold_scores))

    sampler = optuna.samplers.TPESampler(seed=RANDOM_SEED)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(
        objective,
        n_trials=OPTUNA_TRIALS_PER_SPLIT,
        show_progress_bar=False,
        n_jobs=1,
    )
    return study.best_params, (
        f"Optuna completed {OPTUNA_TRIALS_PER_SPLIT} inner-CV trials; "
        f"best inner RMSE={study.best_value:.4f}"
    )


def main():
    print("AquaViz — Final Recharge Model Training")
    print("=" * 78)

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Tier A dataset not found:\n{DATA_PATH}\n"
            "Run the leakage-free dataset rebuild first."
        )
    if not REPORT_PATH.exists():
        raise FileNotFoundError(
            f"Dataset report not found:\n{REPORT_PATH}"
        )

    OUT.mkdir(parents=True, exist_ok=True)
    existing = [
        p.name for p in [
            METRICS_CSV, SUMMARY_CSV, PREDICTIONS_CSV,
            REPORT_JSON, MODEL_PATH
        ] if p.exists()
    ]
    if existing:
        raise FileExistsError(
            f"Refusing to overwrite previous training outputs: {existing}. "
            "Move/archive the existing training output folder first."
        )

    dataset_report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    print("Loading Tier A only...")
    df = pd.read_parquet(DATA_PATH)

    required = [TARGET, GROUP] + NUMERIC_FEATURES + CATEGORICAL_FEATURES
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f"Tier A parquet is missing columns: {missing}")

    # Enforce Tier A and finite, non-null target rows.
    if "dataset_tier" in df.columns:
        df = df[
            df["dataset_tier"].astype(str)
            == "TIER_A_HISTORICAL_ONLY_PROVISIONAL"
        ].copy()

    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=[TARGET, GROUP]).copy()
    df[GROUP] = df[GROUP].astype(str).str.strip()
    df = df[df[GROUP].ne("")].copy()

    # Ensure categorical fields are consistently strings/missing values.
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].where(df[col].notna(), np.nan)
        df[col] = df[col].astype("object")

    # Only explicitly approved features enter X. Station code, dates, target
    # lineage, Sy, recession parameters, observed event rise, and labels are
    # intentionally excluded.
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols].copy()
    y = df[TARGET].astype(float).copy()
    groups = df[GROUP].astype(str).copy()

    station_count = groups.nunique()
    if station_count < 10:
        raise RuntimeError(
            f"Only {station_count} stations available. "
            "This is too few for the configured unseen-station validation."
        )
    if len(df) < 100:
        raise RuntimeError(f"Only {len(df)} Tier A rows available.")

    print(f"Tier A rows: {len(df):,}")
    print(f"Stations: {station_count:,}")
    print(f"Numeric features: {len(NUMERIC_FEATURES)}")
    print(f"Categorical features: {len(CATEGORICAL_FEATURES)}")
    print(
        "Target range: "
        f"{y.min():.4f} to {y.max():.4f} mm; "
        f"median={y.median():.4f}"
    )
    print("Station identifiers are used only for grouping, never as predictors.")
    print("Tier B is not loaded into the training experiment.")

    splitter = GroupShuffleSplit(
        n_splits=N_REPEATS,
        test_size=TEST_STATION_FRACTION,
        random_state=RANDOM_SEED,
    )

    model_names = [
        "DummyMedian",
        "DummyMean",
        "RandomForest",
        "ExtraTrees",
        "HistGradientBoosting",
        "ANN_MLP",
    ]

    all_metrics = []
    all_predictions = []
    tuning_log = []

    for split_no, (train_idx, test_idx) in enumerate(
        splitter.split(X, y, groups), start=1
    ):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        g_train, g_test = groups.iloc[train_idx], groups.iloc[test_idx]

        train_stations = set(g_train.unique())
        test_stations = set(g_test.unique())
        overlap = train_stations.intersection(test_stations)
        if overlap:
            raise RuntimeError(
                f"Station leakage detected in split {split_no}: {sorted(overlap)}"
            )

        print("\n" + "-" * 78)
        print(
            f"Split {split_no}/{N_REPEATS}: "
            f"{len(train_stations)} train stations, "
            f"{len(test_stations)} unseen test stations"
        )

        # Tune HGB using only this split's training stations.
        best_hgb_params, tune_message = tune_hgb_with_optuna(
            X_train.reset_index(drop=True),
            y_train.reset_index(drop=True),
            g_train.reset_index(drop=True),
            NUMERIC_FEATURES,
            CATEGORICAL_FEATURES,
        )
        tuning_log.append({
            "split": split_no,
            "message": tune_message,
            "best_params": best_hgb_params,
        })
        print(tune_message)

        for model_name in model_names:
            params = best_hgb_params if (
                model_name == "HistGradientBoosting"
                and best_hgb_params is not None
            ) else None

            model = build_model(
                model_name,
                NUMERIC_FEATURES,
                CATEGORICAL_FEATURES,
                params,
            )
            model.fit(X_train, y_train)
            pred = model.predict(X_test)

            metrics = evaluate(y_test, pred, g_test)
            row = {
                "split": split_no,
                "model": model_name,
                "train_rows": int(len(train_idx)),
                "test_rows": int(len(test_idx)),
                "train_stations": int(len(train_stations)),
                "test_stations": int(len(test_stations)),
                **{k: v for k, v in metrics.items()
                   if k != "station_metrics"},
            }
            all_metrics.append(row)

            for i, (actual, predicted, station) in enumerate(
                zip(y_test.to_numpy(), pred, g_test.to_numpy())
            ):
                all_predictions.append({
                    "split": split_no,
                    "model": model_name,
                    "station_code": str(station),
                    "actual_target_mm": float(actual),
                    "predicted_target_mm": float(predicted),
                    "absolute_error_mm": float(abs(actual - predicted)),
                })

            print(
                f"{model_name:22s} "
                f"R2={metrics['r2']:8.4f} "
                f"RMSE={metrics['rmse']:9.4f} "
                f"MAE={metrics['mae']:8.4f} "
                f"Station-RMSE={metrics['station_balanced_rmse']:9.4f}"
            )

    metrics_df = pd.DataFrame(all_metrics)
    predictions_df = pd.DataFrame(all_predictions)

    summary = (
        metrics_df.groupby("model")
        .agg(
            mean_r2=("r2", "mean"),
            std_r2=("r2", "std"),
            mean_rmse=("rmse", "mean"),
            std_rmse=("rmse", "std"),
            mean_mae=("mae", "mean"),
            std_mae=("mae", "std"),
            mean_station_balanced_rmse=("station_balanced_rmse", "mean"),
            std_station_balanced_rmse=("station_balanced_rmse", "std"),
            mean_station_balanced_mae=("station_balanced_mae", "mean"),
            mean_nse=("nse", "mean"),
            mean_pbias_percent=("pbias_percent", "mean"),
        )
        .reset_index()
        .sort_values("mean_station_balanced_rmse")
    )

    metrics_df.to_csv(METRICS_CSV, index=False)
    summary.to_csv(SUMMARY_CSV, index=False)
    predictions_df.to_csv(PREDICTIONS_CSV, index=False)

    baseline_row = summary.loc[summary["model"] == "DummyMedian"]
    if baseline_row.empty:
        raise RuntimeError("DummyMedian baseline results missing.")
    baseline_rmse = float(
        baseline_row.iloc[0]["mean_station_balanced_rmse"]
    )

    eligible = summary[
        (summary["model"] != "DummyMedian")
        & (summary["model"] != "DummyMean")
        & (summary["mean_r2"] > 0)
        & (
            summary["mean_station_balanced_rmse"]
            <= baseline_rmse * (1.0 - MIN_RMSE_IMPROVEMENT)
        )
    ].copy()

    selected_model_name = None
    selected_model = None
    model_save_status = "NOT_SAVED_NO_MODEL_MET_BASELINE_GATE"

    if not eligible.empty:
        selected_model_name = str(
            eligible.sort_values("mean_station_balanced_rmse")
            .iloc[0]["model"]
        )
        # Refit the selected model on all Tier A rows. For HGB, use a fresh
        # Optuna study on all rows only after validation is complete; the
        # final artifact is marked research/provisional, not deployment-ready.
        if selected_model_name == "HistGradientBoosting":
            final_params, final_tune_message = tune_hgb_with_optuna(
                X.reset_index(drop=True),
                y.reset_index(drop=True),
                groups.reset_index(drop=True),
                NUMERIC_FEATURES,
                CATEGORICAL_FEATURES,
            )
            if final_params is None:
                final_params = None
            tuning_log.append({
                "split": "final_refit",
                "message": final_tune_message,
                "best_params": final_params,
            })
            selected_model = build_model(
                selected_model_name,
                NUMERIC_FEATURES,
                CATEGORICAL_FEATURES,
                final_params,
            )
        else:
            selected_model = build_model(
                selected_model_name,
                NUMERIC_FEATURES,
                CATEGORICAL_FEATURES,
            )
        selected_model.fit(X, y)
        artifact = {
            "model": selected_model,
            "model_name": selected_model_name,
            "target": TARGET,
            "target_interpretation": (
                "Historical-only recession-corrected provisional WTF/Sy scenario; "
                "not measured recharge."
            ),
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "station_count": int(station_count),
            "training_rows": int(len(df)),
            "validation": "Repeated GroupShuffleSplit by station",
            "validation_summary": summary.to_dict(orient="records"),
            "warning": (
                "Research model only. External field validation is required "
                "before operational use."
            ),
        }
        joblib.dump(artifact, MODEL_PATH)
        model_save_status = "SAVED_RESEARCH_MODEL_PASSED_INTERNAL_GATE"

    report = {
        "status": "COMPLETED",
        "dataset": str(DATA_PATH),
        "rows_used": int(len(df)),
        "stations_used": int(station_count),
        "tier_b_used": False,
        "target": TARGET,
        "target_interpretation": (
            "Historical-only recession-corrected WTF/Sy scenario; "
            "not independently measured recharge."
        ),
        "features_used": feature_cols,
        "station_code_used_as_predictor": False,
        "validation": {
            "method": "Repeated GroupShuffleSplit by station",
            "repeats": N_REPEATS,
            "test_station_fraction": TEST_STATION_FRACTION,
            "seed": RANDOM_SEED,
            "station_overlap_checked": True,
            "optuna_trials_per_outer_split": OPTUNA_TRIALS_PER_SPLIT,
            "optuna_inner_cv_splits": INNER_CV_SPLITS,
            "tuning_log": tuning_log,
        },
        "baseline_dummy_median_station_balanced_rmse": baseline_rmse,
        "minimum_required_rmse_improvement_fraction": MIN_RMSE_IMPROVEMENT,
        "selected_model": selected_model_name,
        "model_save_status": model_save_status,
        "model_artifact": str(MODEL_PATH) if selected_model is not None else None,
        "summary_csv": str(SUMMARY_CSV),
        "split_metrics_csv": str(METRICS_CSV),
        "out_of_station_predictions_csv": str(PREDICTIONS_CSV),
        "limitations": [
            "The target is a provisional WTF/Sy-derived scenario, not measured recharge.",
            "Only 25 stations are represented; repeated grouped holdouts provide an initial, uncertain estimate of unseen-station performance.",
            "Rainfall and ET are district-level aggregates; units and spatial representativeness need domain validation.",
            "Groundwater measurement sign/reference convention is not confirmed for every station.",
            "Internal model performance does not establish nationwide or field accuracy.",
            "A saved model is a research artifact and must not be deployed as a validated recharge estimator without independent field validation."
        ],
    }
    REPORT_JSON.write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )

    print("\n" + "=" * 78)
    print("REPEATED UNSEEN-STATION VALIDATION SUMMARY")
    print("=" * 78)
    with pd.option_context(
        "display.max_columns", None,
        "display.width", 220,
        "display.float_format", lambda x: f"{x:.4f}",
    ):
        print(summary.to_string(index=False))

    print("\nDummyMedian station-balanced RMSE:", f"{baseline_rmse:.4f}")
    print("Selected model:", selected_model_name or "NONE")
    print("Model save status:", model_save_status)
    print("Output folder:", OUT.resolve())
    print("\nInterpret all scores as prediction of a provisional scenario target,")
    print("not as validated physical recharge accuracy.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n[STOP] {type(exc).__name__}: {exc}")
        raise
