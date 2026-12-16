from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from telemetry_time import report_times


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


def render_weekly_analysis(
    data: pd.DataFrame,
    display_names: dict[str, str],
) -> None:
    st.subheader("Analisis perubahan telemetri mingguan")
    st.caption(
        "Pilih satu jenis telemetry dan parameter agar sumber pengukuran tidak "
        "tercampur. Minggu dihitung Senin–Minggu; untuk PCU, System Time digunakan "
        "jika tersedia."
    )

    working = data.copy()
    if "ground_station" not in working.columns:
        working["ground_station"] = "Tidak diketahui"
    working["ground_station"] = (
        working["ground_station"].fillna("Tidak diketahui").astype(str)
    )

    station_options = [
        "Semua stasiun",
        *sorted(working["ground_station"].dropna().unique()),
    ]
    selected_station = st.sidebar.selectbox(
        "Stasiun analisis mingguan",
        station_options,
        key="weekly_station",
    )
    if selected_station != "Semua stasiun":
        working = working[working["ground_station"] == selected_station]

    weekly_types = []
    metrics_by_type = {}
    excluded_metrics = {"gps_week", "gps_sow_s", "gps_utc_s", "sts_seq_num"}
    for telemetry_type, telemetry_frame in working.groupby("telemetry_type"):
        available_metrics = [
            column
            for column in telemetry_frame.select_dtypes(include="number").columns
            if telemetry_frame[column].notna().any()
            and column not in excluded_metrics
        ]
        if available_metrics:
            weekly_types.append(str(telemetry_type))
            metrics_by_type[str(telemetry_type)] = available_metrics

    if not weekly_types:
        st.info("Tidak ada parameter numerik untuk analisis mingguan pada filter ini.")
        return

    default_type = "PCU" if "PCU" in weekly_types else weekly_types[0]
    telemetry_type = st.selectbox(
        "Jenis telemetry",
        weekly_types,
        index=weekly_types.index(default_type),
        key="weekly_telemetry_type",
    )
    available_metrics = metrics_by_type[telemetry_type]
    preferred_metric = next(
        (
            candidate
            for candidate in ("p_sol_total_w", "batt_1_ma", "css_x_plus_ma")
            if candidate in available_metrics
        ),
        available_metrics[0],
    )
    metric = st.selectbox(
        "Parameter yang dianalisis",
        available_metrics,
        index=available_metrics.index(preferred_metric),
        format_func=lambda column: display_names.get(column, column),
        key="weekly_telemetry_metric",
    )

    weekly_data = working[
        working["telemetry_type"].astype(str) == telemetry_type
    ].copy()
    weekly_data["report_time"] = report_times(weekly_data)
    summary, excluded_rows = build_weekly_summary(weekly_data, metric)
    if excluded_rows:
        st.warning(
            f"{excluded_rows:,} baris dikecualikan karena timestamp telemetrinya "
            "berbeda lebih dari 7 hari dari waktu awal pass. Ini mencegah timestamp "
            "anomali menggeser analisis ke minggu yang salah."
        )

    if summary.empty:
        st.info("Belum ada nilai dan timestamp valid untuk parameter ini.")
        return

    observed = summary[summary["sample_count"] > 0].copy()
    if observed.empty:
        st.info("Belum ada nilai dan timestamp valid untuk parameter ini.")
        return

    week_ranges = {
        "8 minggu terakhir": 8,
        "12 minggu terakhir": 12,
        "26 minggu terakhir": 26,
        "52 minggu terakhir": 52,
        "Seluruh periode": None,
    }
    selected_range = st.selectbox(
        "Rentang minggu yang ditampilkan",
        list(week_ranges),
        index=1,
        key="weekly_display_range",
    )
    weeks_to_show = week_ranges[selected_range]
    visible = summary.tail(weeks_to_show) if weeks_to_show is not None else summary
    visible_observed = visible[visible["sample_count"] > 0].copy()

    latest = observed.iloc[-1]
    metrics = st.columns(3)
    metrics[0].metric(
        "Median minggu terbaru",
        f"{latest['median_value']:,.4g}",
        border=True,
    )
    metrics[1].metric(
        "Sampel minggu terbaru",
        f"{int(latest['sample_count']):,}",
        border=True,
    )
    if latest["previous_week_samples"] > 0 and pd.notna(latest["median_change"]):
        change_text = f"{latest['median_change']:+,.4g}"
        if pd.notna(latest["median_change_percent"]):
            change_text += f" ({latest['median_change_percent']:+.2f}%)"
        else:
            change_text += (
                " (persentase tidak dihitung karena median minggu sebelumnya 0)"
            )
    else:
        change_text = "Tidak ada data minggu sebelumnya"
    metrics[2].metric(
        "Perubahan vs minggu kalender sebelumnya",
        change_text,
        border=True,
    )

    metric_label = display_names.get(metric, metric)
    median_chart_data = visible[["week_start", "median_value"]].rename(
        columns={
            "week_start": "Awal minggu",
            "median_value": "Median mingguan",
        }
    )
    median_figure = px.line(
        median_chart_data,
        x="Awal minggu",
        y="Median mingguan",
        markers=True,
        title=f"Median mingguan — {metric_label}",
    )
    st.plotly_chart(
        median_figure,
        width="stretch",
        alt=f"Median mingguan {metric_label}",
    )

    changes = visible_observed.dropna(subset=["median_change_percent"])
    if not changes.empty:
        change_figure = px.bar(
            changes,
            x="week_start",
            y="median_change_percent",
            title="Perubahan median terhadap minggu kalender sebelumnya",
            labels={
                "week_start": "Awal minggu",
                "median_change_percent": "Perubahan median [%]",
            },
        )
        st.plotly_chart(
            change_figure,
            width="stretch",
            alt="Persentase perubahan median dari minggu kalender sebelumnya",
        )
    else:
        st.info(
            "Belum ada minggu berurutan dengan data yang cukup untuk menghitung "
            "perubahan persentase."
        )

    weekly_table = visible_observed[
        [
            "week_start",
            "sample_count",
            "pass_count",
            "median_value",
            "previous_week_samples",
            "median_change",
            "median_change_percent",
        ]
    ].rename(
        columns={
            "week_start": "Awal minggu",
            "sample_count": "Jumlah sampel",
            "pass_count": "Jumlah pass",
            "median_value": "Median mingguan",
            "previous_week_samples": "Sampel minggu sebelumnya",
            "median_change": "Selisih median vs minggu sebelumnya",
            "median_change_percent": "Perubahan median [%]",
        }
    )
    st.dataframe(
        weekly_table,
        hide_index=True,
        alt="Ringkasan perubahan parameter telemetri per minggu",
    )
    st.caption(
        "Perubahan dihitung terhadap minggu kalender sebelumnya (Senin–Minggu), "
        "bukan minggu terakhir yang kebetulan memiliki data. Median lebih tahan "
        "terhadap pencilan; sampel kosong ditampilkan sebagai jeda. Nilai naik/turun "
        "adalah perubahan telemetri, bukan penilaian kesehatan satelit."
    )
