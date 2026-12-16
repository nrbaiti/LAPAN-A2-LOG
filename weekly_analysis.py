from __future__ import annotations

import pandas as pd


PASS_TIMESTAMP_TOLERANCE = pd.Timedelta(days=7)


def build_weekly_summary(
    frame: pd.DataFrame,
    metric_column: str,
) -> tuple[pd.DataFrame, int]:
    required_columns = {"report_time", "telemetry_type", "pass_id", metric_column}
    missing_columns = required_columns.difference(frame.columns)
    if missing_columns:
        raise ValueError(
            f"Kolom analisis mingguan tidak ditemukan: {', '.join(sorted(missing_columns))}"
        )

    working = frame.copy()
    working["report_time"] = pd.to_datetime(
        working["report_time"],
        format="mixed",
        errors="coerce",
    )
    working[metric_column] = pd.to_numeric(
        working[metric_column],
        errors="coerce",
    )

    pass_start = pd.to_datetime(
        working["pass_start_time"],
        format="mixed",
        errors="coerce",
    ) if "pass_start_time" in working.columns else pd.Series(
        pd.NaT,
        index=working.index,
        dtype="datetime64[ns]",
    )
    timestamp_mismatch = (
        working["report_time"].notna()
        & pass_start.notna()
        & ((working["report_time"] - pass_start).abs() > PASS_TIMESTAMP_TOLERANCE)
    )
    excluded_timestamp_rows = int(timestamp_mismatch.sum())

    working = working.loc[
        ~timestamp_mismatch
        & working["report_time"].notna()
        & working[metric_column].notna()
    ].copy()
    if working.empty:
        return pd.DataFrame(), excluded_timestamp_rows

    working["week_start"] = (
        working["report_time"].dt.to_period("W-SUN").dt.start_time
    )
    observed = (
        working.groupby(["telemetry_type", "week_start"], dropna=False)
        .agg(
            sample_count=(metric_column, "count"),
            pass_count=("pass_id", "nunique"),
            median_value=(metric_column, "median"),
            mean_value=(metric_column, "mean"),
            minimum_value=(metric_column, "min"),
            maximum_value=(metric_column, "max"),
        )
    )

    all_weeks = pd.date_range(
        observed.index.get_level_values("week_start").min(),
        observed.index.get_level_values("week_start").max(),
        freq="W-MON",
    )
    summaries = []
    for telemetry_type in observed.index.get_level_values(
        "telemetry_type"
    ).unique():
        type_summary = observed.xs(telemetry_type, level="telemetry_type")
        type_summary = type_summary.reindex(all_weeks)
        type_summary.index.name = "week_start"
        type_summary["telemetry_type"] = telemetry_type
        type_summary["sample_count"] = type_summary["sample_count"].fillna(0).astype(int)
        type_summary["pass_count"] = type_summary["pass_count"].fillna(0).astype(int)
        type_summary["previous_week_samples"] = type_summary["sample_count"].shift(
            1, fill_value=0
        )
        type_summary["median_change"] = type_summary["median_value"].diff()
        previous_median = type_summary["median_value"].shift(1)
        type_summary["median_change_percent"] = (
            type_summary["median_value"].div(previous_median).sub(1).mul(100)
        )
        type_summary.loc[previous_median.eq(0), "median_change_percent"] = float(
            "nan"
        )
        summaries.append(type_summary.reset_index())

    return pd.concat(summaries, ignore_index=True), excluded_timestamp_rows
