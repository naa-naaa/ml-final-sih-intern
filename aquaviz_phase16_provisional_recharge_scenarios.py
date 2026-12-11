"""
AquaViz Phase 16 — Provisional Recharge Calculation Using Strict Sy Candidates

Uses ONLY sy_candidate from ggz_reference_sy_matches_v2.csv when all conditions
hold:
  - match_status == CLOSE_AND_AQUIFER_AGREES_REVIEW_REQUIRED
  - aquifer_type_agreement is true
  - nearest_distance_km <= 1.0
  - 0 < sy_candidate < 1

Never uses reference_sy directly. All assignments remain review-required,
because the source file says sy_assignment_is_confirmed = NO (where available)
and GGZ measurement sign/reference convention is not confirmed.

Formula:
  recharge_mm_scenario = Sy_candidate * corrected_rise_m * 1000

This is a provisional scenario calculation, NOT validated recharge.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

BASE = Path("data/processed/recharge_data_clean")
EVENTS_FILE = BASE / "phase13_provisional_wtf_corrected_rise_events.csv"
MATCH_FILE = BASE / "ggz_reference_sy_matches_v2.csv"

OUT_EVENTS = BASE / "phase16_provisional_recharge_scenarios.csv"
OUT_STATIONS = BASE / "phase16_station_recharge_scenario_summary.csv"
OUT_REPORT = BASE / "phase16_provisional_recharge_report.txt"

def as_bool(series):
    return series.astype(str).str.strip().str.lower().isin(["true", "1", "yes"])

def main():
    print("AquaViz Phase 16 — Provisional Recharge Scenario Calculation")
    print("=" * 72)

    for path in [EVENTS_FILE, MATCH_FILE]:
        if not path.exists():
            print(f"[ERROR] Required file missing: {path}")
            sys.exit(1)

    events = pd.read_csv(EVENTS_FILE, low_memory=False)
    sy = pd.read_csv(MATCH_FILE, low_memory=False)

    event_required = [
        "station_code", "observation_date",
        "provisional_recession_corrected_rise_m", "wtf_input_status",
    ]
    sy_required = [
        "ggz_station_code", "sy_candidate", "match_status",
        "aquifer_type_agreement", "nearest_distance_km",
        "reference_station_code_as_in_csv", "reference_station_name",
        "reference_aquifer_type", "ggz_aquifer_type", "reference_sy",
    ]
    for label, frame, required in [
        ("Phase 13 events", events, event_required),
        ("Sy reference match file", sy, sy_required),
    ]:
        missing = [c for c in required if c not in frame.columns]
        if missing:
            print(f"[ERROR] {label} missing columns: {missing}")
            sys.exit(1)

    events["station_code"] = events["station_code"].astype(str).str.strip()
    sy["ggz_station_code"] = sy["ggz_station_code"].astype(str).str.strip()

    for col in [
        "provisional_recession_corrected_rise_m",
    ]:
        events[col] = pd.to_numeric(events[col], errors="coerce")

    for col in ["sy_candidate", "nearest_distance_km", "reference_sy"]:
        sy[col] = pd.to_numeric(sy[col], errors="coerce")

    # One record per GGZ station is expected. Fail loudly rather than multiplying events.
    dup = sy["ggz_station_code"].duplicated(keep=False)
    if dup.any():
        duplicate_codes = sy.loc[dup, "ggz_station_code"].drop_duplicates().tolist()
        print(f"[ERROR] Duplicate GGZ station codes in Sy match file: {len(duplicate_codes)}")
        print("Resolve duplicates before joining. Examples:", duplicate_codes[:10])
        sys.exit(1)

    sy["aquifer_agrees_bool"] = as_bool(sy["aquifer_type_agreement"])
    sy["strict_match_status"] = (
        sy["match_status"].astype(str).str.strip()
        == "CLOSE_AND_AQUIFER_AGREES_REVIEW_REQUIRED"
    )
    sy["strict_distance_ok"] = sy["nearest_distance_km"].le(1.0)
    sy["strict_sy_ok"] = sy["sy_candidate"].gt(0) & sy["sy_candidate"].lt(1)

    sy["strict_sy_eligible_for_scenario"] = (
        sy["strict_match_status"]
        & sy["aquifer_agrees_bool"]
        & sy["strict_distance_ok"]
        & sy["strict_sy_ok"]
    )

    join_cols = [
        "ggz_station_code", "sy_candidate", "match_status",
        "aquifer_type_agreement", "nearest_distance_km",
        "reference_station_code_as_in_csv", "reference_station_name",
        "reference_aquifer_type", "ggz_aquifer_type", "reference_sy",
        "strict_sy_eligible_for_scenario",
    ]
    merged = events.merge(
        sy[join_cols],
        left_on="station_code",
        right_on="ggz_station_code",
        how="left",
        validate="many_to_one",
    )

    merged["sy_assignment_status"] = "HOLD_NO_STRICT_SY_CANDIDATE"
    merged.loc[
        merged["strict_sy_eligible_for_scenario"].fillna(False),
        "sy_assignment_status",
    ] = "PROVISIONAL_REFERENCE_MATCH_REQUIRES_MANUAL_REVIEW"

    valid_rise = merged["provisional_recession_corrected_rise_m"].notna() & (
        merged["provisional_recession_corrected_rise_m"] > 0
    )
    valid_sy = merged["strict_sy_eligible_for_scenario"].fillna(False)
    calculate = valid_rise & valid_sy

    merged["provisional_sy_used"] = np.where(
        calculate, merged["sy_candidate"], np.nan
    )
    merged["provisional_recharge_mm_scenario"] = np.where(
        calculate,
        merged["sy_candidate"]
        * merged["provisional_recession_corrected_rise_m"]
        * 1000.0,
        np.nan,
    )
    merged["recharge_interpretation"] = np.where(
        calculate,
        "PROVISIONAL_SCENARIO_NOT_VALIDATED_RECHARGE",
        "NOT_CALCULATED_NO_STRICT_SY_MATCH_OR_VALID_CORRECTED_RISE",
    )
    merged["measurement_convention_warning"] = (
        "GGZ_DEPTH_SIGN_AND_REFERENCE_CONVENTION_NOT_CONFIRMED"
    )
    merged["sy_confirmation_warning"] = (
        "REFERENCE_MATCH_REQUIRES_MANUAL_REVIEW; SOURCE_ASSIGNMENT_NOT_CONFIRMED"
    )
    # Keep reference_sy for audit only; it is never used in the formula.

    station = merged.groupby("station_code", dropna=False).agg(
        event_count=("station_code", "size"),
        events_with_corrected_rise=("provisional_recession_corrected_rise_m", "count"),
        strict_sy_candidate=("strict_sy_eligible_for_scenario", "max"),
        sy_candidate_value=("sy_candidate", "first"),
        sy_match_status=("match_status", "first"),
        reference_station_name=("reference_station_name", "first"),
        reference_distance_km=("nearest_distance_km", "first"),
        scenario_event_count=("provisional_recharge_mm_scenario", "count"),
        median_scenario_recharge_mm=("provisional_recharge_mm_scenario", "median"),
        mean_scenario_recharge_mm=("provisional_recharge_mm_scenario", "mean"),
        max_scenario_recharge_mm=("provisional_recharge_mm_scenario", "max"),
    ).reset_index()

    station["station_recharge_status"] = np.where(
        station["scenario_event_count"] > 0,
        "PROVISIONAL_SCENARIO_REQUIRES_REVIEW",
        "NO_RECHARGE_SCENARIO_CALCULATED",
    )

    BASE.mkdir(parents=True, exist_ok=True)
    merged.to_csv(OUT_EVENTS, index=False)
    station.to_csv(OUT_STATIONS, index=False)

    total_stations = merged["station_code"].nunique()
    eligible_stations = int(
        merged.loc[merged["strict_sy_eligible_for_scenario"].fillna(False), "station_code"].nunique()
    )
    scenario_events = int(merged["provisional_recharge_mm_scenario"].notna().sum())
    unique_strict_sy = int(
        sy["strict_sy_eligible_for_scenario"].sum()
    )

    report = [
        "AquaViz Phase 16 — Provisional Recharge Scenario Calculation",
        "=" * 72,
        f"Phase 13 event rows: {len(merged):,}",
        f"Stations represented: {total_stations:,}",
        f"Strict Sy candidate stations in full reference file: {unique_strict_sy:,}",
        f"Phase 13 stations with strict Sy candidate: {eligible_stations:,}",
        f"Events with provisional recharge scenario calculated: {scenario_events:,}",
        "",
        "Sy selection rules:",
        "- Used sy_candidate only; reference_sy was not used in the calculation.",
        "- Required close match status, aquifer type agreement, distance <= 1 km,",
        "  and a positive Sy fraction less than 1.",
        "- All selected values remain provisional and require manual source review.",
        "",
        "Formula:",
        "  provisional recharge scenario (mm) = Sy candidate * corrected rise (m) * 1000",
        "",
        "Critical limitations:",
        "- GGZ depth sign/reference convention is not confirmed for all stations.",
        "- Reference Sy matches are candidates, not confirmed station-specific Sy measurements.",
        "- This output is a scenario dataset, not validated recharge or ground-truth ML labels.",
        "",
        f"Event scenarios: {OUT_EVENTS}",
        f"Station summary: {OUT_STATIONS}",
    ]
    OUT_REPORT.write_text("\n".join(report) + "\n", encoding="utf-8")

    print(f"Phase 13 event rows: {len(merged):,}")
    print(f"Stations represented: {total_stations:,}")
    print(f"Strict Sy candidate stations in full reference file: {unique_strict_sy:,}")
    print(f"Phase 13 stations with strict Sy candidate: {eligible_stations:,}")
    print(f"Events with provisional recharge scenario: {scenario_events:,}")
    print("\nOutputs:")
    print(f"  Event scenarios: {OUT_EVENTS.resolve()}")
    print(f"  Station summary: {OUT_STATIONS.resolve()}")
    print(f"  Report: {OUT_REPORT.resolve()}")
    print("\n[SUCCESS] Provisional recharge scenario calculation completed.")
    print("[NOTE] Only strict sy_candidate matches were used; no reference_sy fallback.")

if __name__ == "__main__":
    main()
