from pathlib import Path
import duckdb
import json

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "data" / "processed" / "groundwater_ggz_clean.parquet"
OUTPUT = ROOT / "data" / "processed" / "groundwater_ggz_daily_clean.parquet"
REPORT = ROOT / "data" / "processed" / "ggz_daily_build_report.json"

con = duckdb.connect()

source = SOURCE.as_posix().replace("'", "''")
output = OUTPUT.as_posix().replace("'", "''")

con.execute(f"""
    COPY (
        SELECT
            agencyName,
            stationCode,
            first(stationName) AS stationName,
            first(state) AS state,
            first(district) AS district,
            first(latitude) AS latitude,
            first(longitude) AS longitude,
            CAST(TRY_CAST(dataTime AS TIMESTAMP) AS DATE) AS date,
            MEDIAN(dataValue) AS groundwater_level,
            COUNT(*) AS readings_count,
            first(unit) AS unit,
            first(wellType) AS wellType,
            first(wellAquiferType) AS wellAquiferType
        FROM read_parquet('{source}')
        WHERE TRY_CAST(dataTime AS TIMESTAMP) IS NOT NULL
          AND dataValue IS NOT NULL
        GROUP BY
            agencyName,
            stationCode,
            CAST(TRY_CAST(dataTime AS TIMESTAMP) AS DATE)
    )
    TO '{output}'
    (FORMAT PARQUET, COMPRESSION ZSTD)
""")

stats = con.execute(f"""
    SELECT
        COUNT(*) AS daily_rows,
        COUNT(DISTINCT agencyName || '|' || stationCode) AS stations,
        MIN(date) AS first_date,
        MAX(date) AS last_date
    FROM read_parquet('{output}')
""").fetchone()

report = {
    "source": str(SOURCE),
    "output": str(OUTPUT),
    "aggregation": "Median groundwater level per agency, station and calendar day",
    "daily_rows": stats[0],
    "unique_stations": stats[1],
    "first_date": str(stats[2]),
    "last_date": str(stats[3])
}

REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")

print("Daily dataset created successfully.")
print(f"Daily rows: {stats[0]:,}")
print(f"Unique agency-stations: {stats[1]:,}")
print(f"Date range: {stats[2]} to {stats[3]}")
print(f"Output: {OUTPUT}")
print(f"Report: {REPORT}")

con.close()
