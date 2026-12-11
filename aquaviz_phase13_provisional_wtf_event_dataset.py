"""
AquaViz Phase 13 — Provisional WTF Event Dataset (Recession-Corrected Rise)

This is the next calculation step using the existing Phase 5 daily screening
and Phase 12 station recession summaries.

It calculates:
    observed_water_table_rise_m
    provisional_recession_correction_m
    provisional_recession_corrected_rise_m

Under the provisional depth-below-ground interpretation:
    observed rise = previous depth - current depth
    recession correction = station median recession rate * interval gap
    corrected rise = observed rise + recession correction

IMPORTANT:
- This does NOT calculate recharge in mm because station-specific Sy is not
  confirmed for these stations.
- It does NOT validate the GGZ sign/reference convention.
- Recession slopes are provisional and based on shortlisted dry-window
  candidate segments. Results are scenario inputs, not validated recharge.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

BASE = Path("data/processed/recharge_data_clean")
PHASE5_FILE = BASE / "phase5_provisional_water_table_rise_daily.parquet"
PHASE12_FILE = BASE / "phase12_station_recession_parameters.csv"

OUT_EVENTS = BASE / "phase13_provisional_wtf_corrected_rise_events.csv"
OUT_STATIONS = BASE / "phase13_station_wtf_input_summary.csv"
OUT_REPORT = BASE / "phase13_provisional_wtf_report.txt"

def require_columns(df, cols, label):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{label} is missing columns: {missing}")

def main():
    print("AquaViz Phase 13 — Provisional WTF Event Dataset")
    print("=" * 72)

    if not PHASE5_FILE.exists():
        print(f"[ERROR] Missing Phase 5 file: {PHASE5_FILE}")
        sys.exit(1)
    if not PHASE12_FILE.exists():
        print(f"[ERROR] Missing Phase 12 file: {PHASE12_FILE}")
        sys.exit(1)

    daily = pd.read_parquet(PHASE5_FILE)
    params = pd.read_csv(PHASE12_FILE)

    require_columns(
        daily,
        [
            "station_code", "observation_date", "groundwater_level_m",
            "previous_date", "previous_recorded_depth_m", "gap_days",
            "provisional_water_table_rise_m", "provisional_rise_candidate",
            "measurement_interpretation_status",
        ],
        "Phase 5 daily dataset",
    )
    require_columns(
        params,
        [
            "station_code", "median_recession_rate_m_day",
            "recession_segment_count", "median_fit_r2",
            "median_fit_rmse_m", "median_rainfall_coverage_during",
            "median_rainfall_coverage_prior_7d",
            "provisional_parameter_status",
        ],
        "Phase 12 station parameter file",
    )

    daily["observation_date"] = pd.to_datetime(daily["observation_date"], errors="coerce")
    daily["previous_date"] = pd.to_datetime(daily["previous_date"], errors="coerce")
    for col in [
        "gap_days", "provisional_water_table_rise_m",
        "groundwater_level_m", "previous_recorded_depth_m",
    ]:
        daily[col] = pd.to_numeric(daily[col], errors="coerce")

    params["median_recession_rate_m_day"] = pd.to_numeric(
        params["median_recession_rate_m_day"], errors="coerce"
    )

    # Only retain rows explicitly marked as provisional rise candidates.
    candidate_mask = daily["provisional_rise_candidate"].astype(str).str.lower().isin(
        ["true", "1", "yes"]
    )
    events = daily.loc[candidate_mask].copy()

    # Keep positive rises with valid intervals; preserve all candidates in output
    # but only calculate correction where the required inputs are valid.
    events["observed_water_table_rise_m"] = events["provisional_water_table_rise_m"]
    events["event_input_status"] = "VALID_PROVISIONAL_RISE_EVENT"
    invalid = (
        events["observed_water_table_rise_m"].isna()
        | (events["observed_water_table_rise_m"] <= 0)
        | events["gap_days"].isna()
        | (events["gap_days"] <= 0)
    )
    events.loc[invalid, "event_input_status"] = "HOLD_INVALID_RISE_OR_GAP"

    param_cols = [
        "station_code", "median_recession_rate_m_day",
        "recession_segment_count", "median_fit_r2",
        "median_fit_rmse_m", "median_rainfall_coverage_during",
        "median_rainfall_coverage_prior_7d",
        "provisional_parameter_status",
    ]
    events = events.merge(params[param_cols], on="station_code", how="left", validate="many_to_one")

    events["recession_parameter_match"] = events["median_recession_rate_m_day"].notna()
    events["recession_parameter_evidence"] = np.select(
        [
            ~events["recession_parameter_match"],
            events["recession_segment_count"].fillna(0) >= 2,
        ],
        [
            "NO_PHASE12_STATION_PARAMETER",
            "MULTIPLE_SHORTLISTED_SEGMENTS",
        ],
        default="SINGLE_SHORTLISTED_SEGMENT",
    )

    valid_calc = (
        (events["event_input_status"] == "VALID_PROVISIONAL_RISE_EVENT")
        & events["recession_parameter_match"]
        & (events["median_recession_rate_m_day"] > 0)
    )

    events["provisional_recession_correction_m"] = np.nan
    events["provisional_recession_corrected_rise_m"] = np.nan

    events.loc[valid_calc, "provisional_recession_correction_m"] = (
        events.loc[valid_calc, "median_recession_rate_m_day"]
        * events.loc[valid_calc, "gap_days"]
    )
    events.loc[valid_calc, "provisional_recession_corrected_rise_m"] = (
        events.loc[valid_calc, "observed_water_table_rise_m"]
        + events.loc[valid_calc, "provisional_recession_correction_m"]
    )

    events["wtf_input_status"] = "HOLD_NO_MATCHED_RECESSION_PARAMETER"
    events.loc[
        events["event_input_status"] != "VALID_PROVISIONAL_RISE_EVENT",
        "wtf_input_status",
    ] = "HOLD_INVALID_RISE_OR_GAP"
    events.loc[valid_calc, "wtf_input_status"] = (
        "PROVISIONAL_CORRECTED_RISE_SY_REQUIRED_FOR_RECHARGE"
    )

    events["measurement_convention_warning"] = (
        "DEPTH_BELOW_GROUND_ASSUMPTION_NOT_CONFIRMED_FOR_ALL_GGZ_STATIONS"
    )
    events["specific_yield_status"] = "NOT_ASSIGNED_UNCONFIRMED"
    events["recharge_estimate_mm"] = np.nan

    station = events.groupby("station_code", dropna=False).agg(
        candidate_rise_event_count=("station_code", "size"),
        events_with_recession_parameter=("provisional_recession_corrected_rise_m", "count"),
        median_observed_rise_m=("observed_water_table_rise_m", "median"),
        median_recession_correction_m=("provisional_recession_correction_m", "median"),
        median_corrected_rise_m=("provisional_recession_corrected_rise_m", "median"),
        median_gap_days=("gap_days", "median"),
        median_recession_rate_m_day=("median_recession_rate_m_day", "first"),
        recession_segment_count=("recession_segment_count", "first"),
    ).reset_index()

    station["specific_yield_status"] = "NOT_ASSIGNED_UNCONFIRMED"
    station["recharge_estimate_status"] = "NOT_CALCULATED_SY_REQUIRED"
    station["measurement_convention_status"] = (
        "PROVISIONAL_DEPTH_BELOW_GROUND_INTERPRETATION"
    )

    BASE.mkdir(parents=True, exist_ok=True)
    events.to_csv(OUT_EVENTS, index=False)
    station.to_csv(OUT_STATIONS, index=False)

    matched = int(events["provisional_recession_corrected_rise_m"].notna().sum())
    unmatched = int((~events["recession_parameter_match"]).sum())
    stations_with_params = int(
        events.loc[events["recession_parameter_match"], "station_code"].nunique()
    )
    valid_stations = int(station["station_code"].nunique())

    report = [
        "AquaViz Phase 13 — Provisional WTF Event Dataset",
        "=" * 72,
        f"Phase 5 candidate rise events: {len(events):,}",
        f"Stations represented among events: {valid_stations:,}",
        f"Events with matched Phase 12 recession parameter and valid interval: {matched:,}",
        f"Events without a matched station recession parameter: {unmatched:,}",
        f"Stations with matched recession parameters: {stations_with_params:,}",
        "",
        "Calculation under provisional depth-below-ground interpretation:",
        "  observed rise (m) = previous recorded depth - current depth",
        "  recession correction (m) = station median recession rate (m/day) * gap days",
        "  corrected rise (m) = observed rise + recession correction",
        "",
        "Critical limitations:",
        "- GGZ measurement sign/reference convention is not confirmed for every station.",
        "- Recession parameters are provisional dry-window candidate summaries.",
        "- Specific yield (Sy) is not assigned or inferred by this script.",
        "- Recharge in mm is deliberately left blank; it requires defensible station Sy.",
        "- This output is a provisional WTF input dataset, not validated recharge.",
        "",
        f"Event output: {OUT_EVENTS}",
        f"Station summary: {OUT_STATIONS}",
    ]
    OUT_REPORT.write_text("\n".join(report) + "\n", encoding="utf-8")

    print(f"Phase 5 candidate rise events: {len(events):,}")
    print(f"Stations represented: {valid_stations:,}")
    print(f"Events with calculated provisional corrected rise: {matched:,}")
    print(f"Events without matched recession parameter: {unmatched:,}")
    print(f"Stations with matched recession parameters: {stations_with_params:,}")
    print("\nOutputs:")
    print(f"  Events: {OUT_EVENTS.resolve()}")
    print(f"  Station summary: {OUT_STATIONS.resolve()}")
    print(f"  Report: {OUT_REPORT.resolve()}")
    print("\n[SUCCESS] Provisional WTF corrected-rise dataset created.")
    print("[NOTE] Recharge remains blank until station-specific Sy is defensibly assigned.")

if __name__ == "__main__":
    main()
