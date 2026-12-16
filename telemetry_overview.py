from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from daily_report import FIELD_LABELS


OVERVIEW_FIELDS = {
    "PCU": [
        "p_sol_total_w",
        "p_sol_0_w",
        "p_sol_1_w",
        "p_sol_2_w",
        "batt_1_ma",
        "batt_1_v",
        "batt_2_ma",
        "batt_2_v",
        "batt_3_ma",
        "batt_3_v",
        "u_umpb_v",
        "i_umpb_ma",
        "u_umbb_v",
        "u_vdd_v",
    ],
    "ACS": [
        "wheel_x_speed_rpm",
        "wheel_y_speed_rpm",
        "wheel_z_speed_rpm",
        "wheel_lpn_speed_rpm",
        "wheel_x_angular_velocity_deg_s",
        "wheel_y_angular_velocity_deg_s",
        "wheel_z_angular_velocity_deg_s",
        "wheel_lpn_angular_velocity_deg_s",
        "wheel_x_temperature_c",
        "wheel_y_temperature_c",
        "wheel_z_temperature_c",
        "wheel_lpn_temperature_c",
        "angular_momentum_raw",
    ],
    "GPS": [
        "nav_status",
        "num_tracked_sat",
        "pdop",
        "x_m",
        "y_m",
        "z_m",
        "vx_mps",
        "vy_mps",
        "vz_mps",
    ],
    "VAS_STS": ["roll_deg", "pitch_deg", "yaw_deg"],
    "LTT": [
        "css_x_plus_ma",
        "css_x_minus_ma",
        "css_y_plus_ma",
        "css_y_minus_ma",
        "css_z_plus_ma",
        "css_z_minus_ma",
        "temp_x_plus_c",
        "temp_x_minus_c",
        "temp_y_plus_c",
        "temp_y_minus_c",
        "temp_z_plus_c",
        "temp_z_minus_c",
        "temp_mid_c",
        "ltt_n_angmom_ra",
        "ltt_n_angmom_de",
        "ltt_n_angmom_az",
    ],
    "CSS_CMD": [
        "css_x_plus_ma",
        "css_x_minus_ma",
        "css_y_plus_ma",
        "css_y_minus_ma",
        "css_z_plus_ma",
        "css_z_minus_ma",
    ],
}


def _overview_report_times(data: pd.DataFrame) -> pd.Series:
    fallback = pd.to_datetime(data["timestamp_log"], format="mixed", errors="coerce")
    if "pcu_system_time" not in data.columns:
        return fallback

    pcu_time_text = data["pcu_system_time"].astype("string").str.slice(0, 19)
    pcu_times = pd.to_datetime(
        pcu_time_text,
        format="%Y-%m-%d %H:%M:%S",
        errors="coerce",
    )
    is_pcu = data["telemetry_type"].astype(str).eq("PCU")
    return pcu_times.where(is_pcu, fallback).fillna(fallback)


def prepare_overview_data(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Timestamp | None, int]:
    overview = data.copy()
    overview["report_time"] = _overview_report_times(overview)
    if "pass_start_time" in overview.columns:
        pass_start = pd.to_datetime(
            overview["pass_start_time"],
            format="mixed",
            errors="coerce",
        )
        mismatch = (
            overview["report_time"].notna()
            & pass_start.notna()
            & ((overview["report_time"] - pass_start).abs() > pd.Timedelta(days=7))
        )
    else:
        mismatch = pd.Series(False, index=overview.index)

    excluded_rows = int(mismatch.sum())
    overview = overview.loc[~mismatch & overview["report_time"].notna()].copy()
    if "ground_station" not in overview.columns:
        overview["ground_station"] = "Tidak diketahui"
    overview["ground_station"] = (
        overview["ground_station"].fillna("Tidak diketahui").astype(str)
    )

    latest_time = (
        overview["report_time"].max() if not overview.empty else None
    )
    return overview, latest_time, excluded_rows


def build_overview_snapshot(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for telemetry_type, telemetry_frame in data.groupby("telemetry_type"):
        fields = OVERVIEW_FIELDS.get(str(telemetry_type), [])
        for field in fields:
            if field not in telemetry_frame.columns:
                continue
            available_rows = telemetry_frame.dropna(subset=[field])
            if available_rows.empty:
                continue
            latest = available_rows.sort_values("report_time").iloc[-1]
            pass_id = latest.get("pass_id")
            station = latest.get("ground_station")
            rows.append(
                {
                    "Sistem": str(telemetry_type),
                    "Parameter": FIELD_LABELS.get(field, field),
                    "Nilai terakhir": str(latest[field]),
                    "Waktu": latest["report_time"],
                    "Stasiun": (
                        None if pd.isna(station) else str(station)
                    ),
                    "Pass": None if pd.isna(pass_id) else str(pass_id),
                }
            )
    return pd.DataFrame(rows)


def build_recent_coverage(
    data: pd.DataFrame,
    latest_time: pd.Timestamp,
    days: int = 7,
) -> pd.DataFrame:
    first_day = latest_time.normalize() - pd.Timedelta(days=days - 1)
    recent = data[
        data["report_time"].between(first_day, latest_time, inclusive="both")
    ].copy()
    recent["Hari"] = recent["report_time"].dt.normalize()
    coverage = (
        recent.groupby(["Hari", "telemetry_type"])
        .size()
        .unstack(fill_value=0)
        .reindex(pd.date_range(first_day, latest_time.normalize(), freq="D"), fill_value=0)
    )
    coverage.index.name = "Hari"
    return coverage.reset_index()


def render_telemetry_overview(data: pd.DataFrame) -> None:
    st.subheader("Ikhtisar telemetri")
    st.caption(
        "Ringkasan ini menunjukkan data yang tercatat dan waktu penerimaan/pengukuran "
        "terbaru. Ini bukan diagnosis kesehatan satelit atau penilaian terhadap "
        "batas operasi."
    )

    overview, latest_time, excluded_rows = prepare_overview_data(data)
    station_options = [
        "Semua stasiun",
        *sorted(overview["ground_station"].dropna().unique()),
    ]
    station = st.sidebar.selectbox(
        "Stasiun ikhtisar",
        station_options,
        key="overview_station",
    )
    if station != "Semua stasiun":
        overview = overview[overview["ground_station"] == station].copy()
    if overview.empty:
        st.info("Tidak ada data dengan timestamp valid untuk filter ini.")
        return

    latest_time = overview["report_time"].max()
    first_time = latest_time.normalize() - pd.Timedelta(days=6)
    recent = overview[overview["report_time"].between(first_time, latest_time)]
    passes = recent["pass_id"].nunique() if "pass_id" in recent.columns else 0
    telemetry_count = recent["telemetry_type"].nunique()
    stations_count = recent["ground_station"].nunique()

    metrics = st.columns(4)
    metrics[0].metric(
        "Timestamp terbaru",
        latest_time.strftime("%Y-%m-%d %H:%M:%S"),
        border=True,
    )
    metrics[1].metric("Pass dalam 7 hari data", f"{passes:,}", border=True)
    metrics[2].metric("Jenis telemetry dalam 7 hari", f"{telemetry_count:,}", border=True)
    metrics[3].metric("Stasiun dalam 7 hari", f"{stations_count:,}", border=True)

    if excluded_rows:
        st.warning(
            f"{excluded_rows:,} baris dikecualikan karena timestamp berbeda lebih "
            "dari 7 hari dari waktu awal pass."
        )

    st.markdown("#### Cakupan data selama 7 hari terakhir")
    coverage = build_recent_coverage(overview, latest_time)
    coverage_long = coverage.melt(
        id_vars="Hari",
        var_name="Jenis telemetry",
        value_name="Jumlah sampel",
    )
    coverage_figure = px.bar(
        coverage_long,
        x="Hari",
        y="Jumlah sampel",
        color="Jenis telemetry",
        barmode="stack",
        title="Jumlah sampel per hari berdasarkan timestamp terbaru",
    )
    st.plotly_chart(
        coverage_figure,
        width="stretch",
        alt="Jumlah sampel telemetry per hari untuk tujuh hari terakhir yang tersedia",
    )

    st.markdown("#### Pembacaan terakhir per subsistem")
    snapshot = build_overview_snapshot(overview)
    if snapshot.empty:
        st.info("Belum ada parameter ringkasan yang tersedia untuk subsistem ini.")
    else:
        st.dataframe(
            snapshot.sort_values(["Sistem", "Parameter"]),
            hide_index=True,
            alt="Pembacaan telemetri terakhir beserta waktu, stasiun, dan pass",
        )
