"""
AquaViz Phase 12 — Provisional Recession Parameter Preparation

Purpose
-------
Prepare reviewable station-level recession-rate summaries from the Phase 11
priority shortlist. This is a parameter-preparation step only: it does NOT
calculate recession-corrected recharge, apply specific yield, or create ML
targets.

Input
-----
data/processed/recharge_data_clean/phase11_recession_priority_shortlist.csv

Outputs
-------
phase12_recession_segment_review.csv
phase12_station_recession_parameters.csv
phase12_recession_parameter_report.txt

Run from the aquaviz-ml project root:
    python aquaviz_phase12_recession_parameter_preparation.py
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

BASE_DIR = Path("data/processed/recharge_data_clean")
INPUT_FILE = BASE_DIR / "phase11_recession_priority_shortlist.csv"

SEGMENT_OUTPUT = BASE_DIR / "phase12_recession_segment_review.csv"
STATION_OUTPUT = BASE_DIR / "phase12_station_recession_parameters.csv"
REPORT_OUTPUT = BASE_DIR / "phase12_recession_parameter_report.txt"

REQUIRED_COLUMNS = [
    "segment_id",
    "station_code",
    "segment_start_date",
    "segment_end_date",
    "quality_tier",
    "linear_depth_recession_rate_m_day",
    "linear_fit_r2",
    "linear_fit_rmse_m",
    "rainfall_coverage_fraction_during",
    "rainfall_coverage_fraction_prior_7d",
    "dry_window_candidate_status",
    "recession_physical_validation",
    "rainfall_units_and_semantics",
]


def safe_numeric(series):
    return pd.to_numeric(series, errors="coerce")


def main():
    print("AquaViz Phase 12 — Provisional Recession Parameter Preparation")
    print("=" * 72)

    if not INPUT_FILE.exists():
        print(f"[ERROR] Input file not found: {INPUT_FILE}")
        sys.exit(1)

    df = pd.read_csv(INPUT_FILE)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        print("[ERROR] Phase 11 file is missing required columns:")
        for col in missing:
            print(f"  - {col}")
        print("No outputs were created. Check that the Phase 11 file is the expected version.")
        sys.exit(1)

    if df.empty:
        print("[ERROR] Phase 11 shortlist is empty. No outputs were created.")
        sys.exit(1)

    # Parse dates and numeric fields without silently replacing missing values.
    df["segment_start_date"] = pd.to_datetime(df["segment_start_date"], errors="coerce")
    df["segment_end_date"] = pd.to_datetime(df["segment_end_date"], errors="coerce")

    numeric_cols = [
        "linear_depth_recession_rate_m_day",
        "linear_fit_r2",
        "linear_fit_rmse_m",
        "rainfall_coverage_fraction_during",
        "rainfall_coverage_fraction_prior_7d",
    ]
    for col in numeric_cols:
        df[col] = safe_numeric(df[col])

    df["segment_duration_days"] = (
        df["segment_end_date"] - df["segment_start_date"]
    ).dt.days

    # Informational flags only; they do not remove segments.
    df["rainfall_coverage_review_flag"] = np.where(
        (df["rainfall_coverage_fraction_during"] < 0.80)
        | (df["rainfall_coverage_fraction_prior_7d"] < 0.80),
        "LOW_OR_INCOMPLETE_RAINFALL_COVERAGE_REVIEW",
        "COVERAGE_AT_LEAST_80_PERCENT",
    )

    df["parameter_use_status"] = "PROVISIONAL_RECESSION_RATE_ONLY"
    df.loc[
        df["linear_depth_recession_rate_m_day"].isna()
        | (df["linear_depth_recession_rate_m_day"] <= 0),
        "parameter_use_status",
    ] = "HOLD_INVALID_OR_MISSING_RECESSION_RATE"

    # One row per station. Median is used as a robust descriptive summary;
    # spread and count are retained so the median is not mistaken for certainty.
    grouped = df.groupby("station_code", dropna=False)

    station = grouped.agg(
        recession_segment_count=("segment_id", "nunique"),
        tier_a_segment_count=("quality_tier", lambda s: int((s == "TIER_A_STRONG_LINEAR_FIT").sum())),
        tier_b_segment_count=("quality_tier", lambda s: int((s == "TIER_B_ACCEPTABLE_LINEAR_FIT").sum())),
        first_segment_start=("segment_start_date", "min"),
        last_segment_end=("segment_end_date", "max"),
        median_recession_rate_m_day=("linear_depth_recession_rate_m_day", "median"),
        mean_recession_rate_m_day=("linear_depth_recession_rate_m_day", "mean"),
        min_recession_rate_m_day=("linear_depth_recession_rate_m_day", "min"),
        max_recession_rate_m_day=("linear_depth_recession_rate_m_day", "max"),
        std_recession_rate_m_day=("linear_depth_recession_rate_m_day", "std"),
        median_fit_r2=("linear_fit_r2", "median"),
        median_fit_rmse_m=("linear_fit_rmse_m", "median"),
        median_rainfall_coverage_during=("rainfall_coverage_fraction_during", "median"),
        median_rainfall_coverage_prior_7d=("rainfall_coverage_fraction_prior_7d", "median"),
        min_rainfall_coverage_during=("rainfall_coverage_fraction_during", "min"),
        min_rainfall_coverage_prior_7d=("rainfall_coverage_fraction_prior_7d", "min"),
    ).reset_index()

    station["recession_rate_cv"] = (
        station["std_recession_rate_m_day"]
        / station["mean_recession_rate_m_day"].replace(0, np.nan)
    )

    station["repeat_segment_evidence"] = np.where(
        station["recession_segment_count"] >= 2,
        "MULTIPLE_SHORTLISTED_SEGMENTS",
        "SINGLE_SHORTLISTED_SEGMENT",
    )

    # CV is descriptive, not a validated acceptance threshold.
    station["rate_consistency_note"] = np.select(
        [
            station["recession_segment_count"] < 2,
            station["recession_rate_cv"].isna(),
        ],
        [
            "NOT_ASSESSABLE_SINGLE_SEGMENT",
            "NOT_ASSESSABLE_MISSING_OR_ZERO_MEAN",
        ],
        default="REVIEW_CV_AS_DESCRIPTIVE_SPREAD_ONLY",
    )

    station["provisional_parameter_status"] = (
        "PROVISIONAL_ONLY_SIGN_CONVENTION_AND_HYDROGEOLOGY_UNCONFIRMED"
    )

    # Keep segment review file complete and auditable.
    segment_cols = [
        "segment_id", "station_code", "segment_start_date", "segment_end_date",
        "segment_duration_days", "quality_tier",
        "linear_depth_recession_rate_m_day", "linear_fit_r2",
        "linear_fit_rmse_m", "rainfall_observed_days_during",
        "rainfall_coverage_fraction_during", "rainfall_observed_days_prior_7d",
        "rainfall_coverage_fraction_prior_7d", "rainfall_status_during",
        "rainfall_status_prior_7d", "high_slope_review_flag",
        "dry_window_candidate_status", "recession_physical_validation",
        "rainfall_units_and_semantics", "rainfall_coverage_review_flag",
        "parameter_use_status",
    ]
    segment_cols = [c for c in segment_cols if c in df.columns]
    segment_review = df[segment_cols].sort_values(
        ["station_code", "segment_start_date", "segment_id"],
        na_position="last",
    )

    station = station.sort_values(
        ["recession_segment_count", "median_recession_rate_m_day"],
        ascending=[False, False],
        na_position="last",
    )

    BASE_DIR.mkdir(parents=True, exist_ok=True)
    segment_review.to_csv(SEGMENT_OUTPUT, index=False)
    station.to_csv(STATION_OUTPUT, index=False)

    tier_counts = df["quality_tier"].value_counts(dropna=False).to_dict()
    repeated = int((station["recession_segment_count"] >= 2).sum())
    low_coverage_segments = int(
        (
            (df["rainfall_coverage_fraction_during"] < 0.80)
            | (df["rainfall_coverage_fraction_prior_7d"] < 0.80)
        ).sum()
    )
    valid_rates = int(
        (df["linear_depth_recession_rate_m_day"].notna()
         & (df["linear_depth_recession_rate_m_day"] > 0)).sum()
    )

    report = [
        "AquaViz Phase 12 — Provisional Recession Parameter Preparation",
        "=" * 72,
        f"Priority segments read: {len(df):,}",
        f"Stations represented: {df['station_code'].nunique():,}",
        f"Stations with 2 or more shortlisted segments: {repeated:,}",
        f"Segments with positive, non-missing recession rate: {valid_rates:,}",
        f"Segments flagged for rainfall coverage below 80% in either window: {low_coverage_segments:,}",
        "",
        "Quality tier counts:",
    ]
    for tier, count in sorted(tier_counts.items(), key=lambda x: str(x[0])):
        report.append(f"  {tier}: {count}")

    report += [
        "",
        "Interpretation:",
        "- Station median recession rate is a descriptive summary of shortlisted segment slopes.",
        "- Segment counts and rate spread are retained; a median is not a validated station constant.",
        "- Rainfall coverage below 80% is an informational review flag, not an exclusion rule.",
        "- Recession slopes remain provisional because the GGZ measurement reference/sign convention",
        "  has not been confirmed for every station.",
        "- Rainfall units, interval/cumulative semantics and spatial representativeness remain unverified.",
        "- No specific yield (Sy) is assigned; no recharge estimate or ML target is produced.",
        "- These rates must not yet be presented as validated natural recession constants.",
        "",
        f"Segment review: {SEGMENT_OUTPUT}",
        f"Station parameters: {STATION_OUTPUT}",
    ]
    REPORT_OUTPUT.write_text("\n".join(report) + "\n", encoding="utf-8")

    print(f"Priority segments read: {len(df):,}")
    print(f"Stations represented: {df['station_code'].nunique():,}")
    print(f"Stations with multiple shortlisted segments: {repeated:,}")
    print(f"Segments with positive, non-missing recession rate: {valid_rates:,}")
    print(f"Segments flagged for rainfall coverage review: {low_coverage_segments:,}")
    print("\nOutputs:")
    print(f"  Segment review: {SEGMENT_OUTPUT.resolve()}")
    print(f"  Station parameters: {STATION_OUTPUT.resolve()}")
    print(f"  Report: {REPORT_OUTPUT.resolve()}")
    print("\n[SUCCESS] Phase 12 provisional parameter tables created.")


if __name__ == "__main__":
    main()
