"""
Build one combined AquaViz forecasting .joblib bundle from existing trained models.

Selected policy:
  7d  -> persistence (latest observed groundwater level)
  30d -> XGBoost
  90d -> HistGradientBoosting

No model is trained or changed. Existing artifacts are loaded and copied into
one bundle. The script refuses to overwrite the bundle.

Run from project root:
    python scripts\build_aquaviz_forecasting_bundle.py

The output is:
    data/processed/cgwb_ggz_pipeline/aquaviz_forecasting_bundle_v1.joblib
"""
from pathlib import Path
from datetime import datetime, timezone
import json
import sys

import joblib

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "data" / "processed" / "cgwb_ggz_pipeline"
OUTPUT = DIR / "aquaviz_forecasting_bundle_v1.joblib"
REPORT = DIR / "aquaviz_forecasting_bundle_v1_report.json"

FEATURES = [
    "groundwater_level_m",
    "gw_lag_1d",
    "gw_lag_7d",
    "gw_lag_14d",
    "gw_lag_30d",
    "gw_lag_60d",
    "gw_rolling_mean_7d",
    "gw_rolling_mean_30d",
    "gw_rolling_std_30d",
    "gw_rolling_mean_60d",
    "month",
    "day_of_year",
    "seasonal_sin",
    "seasonal_cos",
]

MODEL_FILES = {
    "30d": DIR / "models" / "xgboost_30d.joblib",
    "90d": DIR / "candidate_models" / "hist_gradient_boosting_90d.joblib",
}

POLICY = {
    "7d": {"algorithm": "persistence", "artifact_key": None,
           "rule": "prediction = latest groundwater_level_m"},
    "30d": {"algorithm": "XGBoost", "artifact_key": "xgboost_30d"},
    "90d": {"algorithm": "HistGradientBoosting",
            "artifact_key": "hist_gradient_boosting_90d"},
}


def main():
    if OUTPUT.exists() or REPORT.exists():
        existing = [str(x) for x in (OUTPUT, REPORT) if x.exists()]
        raise FileExistsError(
            "Refusing to overwrite existing bundle/report:\n" + "\n".join(existing)
        )

    missing = [str(path) for path in MODEL_FILES.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Required trained model files are missing:\n" + "\n".join(missing))

    models = {
        "xgboost_30d": joblib.load(MODEL_FILES["30d"]),
        "hist_gradient_boosting_90d": joblib.load(MODEL_FILES["90d"]),
    }

    bundle = {
        "bundle_name": "AquaViz Groundwater Forecasting Bundle",
        "bundle_version": "1.0.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "prediction_unit": "metres",
        "forecast_horizons_days": [7, 30, 90],
        "features": FEATURES,
        "horizon_policy": POLICY,
        "models": models,
        "input_contract": {
            "one_row_per_station_forecast_origin": True,
            "required_feature_columns": FEATURES,
            "groundwater_level_m_required_for_all_horizons": True,
            "feature_order_must_be_preserved": True,
            "missing_values": "Pass NaN for unavailable lag/rolling features; do not replace with zero.",
        },
        "evaluation_note": (
            "Selected using the reported validation and test metrics. Test metrics "
            "are now used for model selection and should be described as observed "
            "test-set results, not as an untouched final confirmation after selection."
        ),
    }

    joblib.dump(bundle, OUTPUT, compress=3)

    report = {
        "bundle_file": str(OUTPUT),
        "bundle_version": bundle["bundle_version"],
        "feature_count": len(FEATURES),
        "horizon_policy": POLICY,
        "included_model_files": {k: str(v) for k, v in MODEL_FILES.items()},
        "persistence_model_saved": False,
        "persistence_explanation": (
            "Persistence is a deterministic rule and needs no fitted estimator. "
            "The bundle stores its rule in horizon_policy."
        ),
        "models_retrained": False,
        "source_models_modified": False,
    }
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("AquaViz forecasting bundle created.")
    print(f"Bundle: {OUTPUT}")
    print(f"Report: {REPORT}")
    print("7d: persistence")
    print("30d: XGBoost")
    print("90d: HistGradientBoosting")
    print("No models were retrained or modified.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise
