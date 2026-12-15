from __future__ import annotations

from datetime import date

import pandas as pd
import plotly.express as px
import streamlit as st


FIELD_LABELS = {
    "p_sol_0_w": "Panel surya 1 [W]",
    "p_sol_1_w": "Panel surya 2 [W]",
    "p_sol_2_w": "Panel surya 3 [W]",
    "p_sol_total_w": "Total daya panel surya [W]",
    "u_sol_0_v": "Tegangan panel 1 [V]",
    "u_sol_1_v": "Tegangan panel 2 [V]",
    "u_sol_2_v": "Tegangan panel 3 [V]",
    "i_sol_0_ma": "Arus panel 1 [mA]",
    "i_sol_1_ma": "Arus panel 2 [mA]",
    "i_sol_2_ma": "Arus panel 3 [mA]",
    "u_umpb_v": "Tegangan bus UMPB [V]",
    "i_umpb_ma": "Arus bus UMPB [mA]",
    "u_umbb_v": "Tegangan bus UMBB [V]",
    "u_vdd_v": "Tegangan VDD [V]",
    "css_x_plus_ma": "CSS X+ [mA]",
    "css_x_minus_ma": "CSS X- [mA]",
    "css_y_plus_ma": "CSS Y+ [mA]",
    "css_y_minus_ma": "CSS Y- [mA]",
    "css_z_plus_ma": "CSS Z+ [mA]",
    "css_z_minus_ma": "CSS Z- [mA]",
    "temp_x_plus_c": "Temperatur X+ [°C]",
    "temp_x_minus_c": "Temperatur X- [°C]",
    "temp_y_plus_c": "Temperatur Y+ [°C]",
    "temp_y_minus_c": "Temperatur Y- [°C]",
    "temp_z_plus_c": "Temperatur Z+ [°C]",
    "temp_z_minus_c": "Temperatur Z- [°C]",
    "temp_mid_c": "Temperatur tengah [°C]",
    "angular_momentum_raw": "Angular momentum (nilai log; satuan belum diketahui)",
    "pdop": "GPS PDOP",
    "num_tracked_sat": "GPS satelit terlacak",
    "nav_status": "Status navigasi GPS",
    "x_m": "Posisi GPS X [m]",
    "y_m": "Posisi GPS Y [m]",
    "z_m": "Posisi GPS Z [m]",
    "vx_mps": "Kecepatan GPS X [m/s]",
    "vy_mps": "Kecepatan GPS Y [m/s]",
    "vz_mps": "Kecepatan GPS Z [m/s]",
    "ltt_n_angmom_ra": "LTT arah AM RA (satuan/kerangka perlu konfirmasi)",
    "ltt_n_angmom_de": "LTT arah AM Dec (satuan/kerangka perlu konfirmasi)",
    "ltt_n_angmom_az": "LTT arah AM Az (satuan/kerangka perlu konfirmasi)",
}
MONTH_NAMES_ID = (
    "Januari",
    "Februari",
    "Maret",
    "April",
    "Mei",
    "Juni",
    "Juli",
    "Agustus",
    "September",
    "Oktober",
    "November",
    "Desember",
)

for battery_number in (1, 2, 3):
    FIELD_LABELS[f"batt_{battery_number}_ma"] = (
        f"Baterai {battery_number} arus [mA]"
    )
    FIELD_LABELS[f"batt_{battery_number}_v"] = (
        f"Baterai {battery_number} tegangan [V]"
    )

for fuse_number in range(8):
    FIELD_LABELS[f"i_fuse_{fuse_number}_ma"] = f"Arus fuse {fuse_number} [mA]"

for axis in ("x", "y", "z", "lpn"):
    FIELD_LABELS[f"wheel_{axis}_angular_velocity_deg_s"] = (
        f"Wheel {axis.upper()} kecepatan sudut [deg/s]"
    )
    FIELD_LABELS[f"wheel_{axis}_angle_deg"] = f"Wheel {axis.upper()} sudut [deg]"
    FIELD_LABELS[f"wheel_{axis}_speed_rpm"] = f"Wheel {axis.upper()} kecepatan [rpm]"
    FIELD_LABELS[f"wheel_{axis}_temperature_c"] = (
        f"Wheel {axis.upper()} temperatur [°C]"
    )


def _report_times(data: pd.DataFrame) -> pd.Series:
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


def _format_date_id(day: date) -> str:
    return f"{day.day} {MONTH_NAMES_ID[day.month - 1]} {day.year}"


def _available_columns(frame: pd.DataFrame, columns: list[str]) -> list[str]:
    return [
        column
        for column in columns
        if column in frame.columns
        and pd.to_numeric(frame[column], errors="coerce").notna().any()
    ]


def _render_line_chart(
    frame: pd.DataFrame,
    columns: list[str],
    title: str,
    alt: str,
    color_column: str | None = None,
) -> None:
    available = _available_columns(frame, columns)
    if not available:
        st.info("Tidak ada sampel valid untuk grafik ini pada tanggal yang dipilih.")
        return

    chart_data = frame.dropna(subset=["report_time"]).copy()
    for column in available:
        chart_data[column] = pd.to_numeric(chart_data[column], errors="coerce")
    chart_data = chart_data.dropna(subset=available, how="all")
    if chart_data.empty:
        st.info("Tidak ada sampel valid untuk grafik ini pada tanggal yang dipilih.")
        return

    color = None
    labels = {
        "report_time": "Waktu pengukuran",
        **{column: FIELD_LABELS.get(column, column) for column in available},
    }
    if (
        color_column is not None
        and color_column in chart_data.columns
        and chart_data[color_column].nunique(dropna=True) > 1
    ):
        color = color_column
        labels[color_column] = "Sumber telemetry"
    figure = px.line(
        chart_data.sort_values("report_time"),
        x="report_time",
        y=available,
        color=color,
        markers=True,
        labels=labels,
        title=title,
    )
    st.plotly_chart(figure, width="stretch", alt=alt)


def _render_range_summary(frame: pd.DataFrame, columns: list[str]) -> None:
    rows = []
    for column in _available_columns(frame, columns):
        values = pd.to_numeric(frame[column], errors="coerce").dropna()
        if values.empty:
            continue
        rows.append(
            {
                "Parameter": FIELD_LABELS.get(column, column),
                "Sampel": len(values),
                "Minimum": values.min(),
                "Median": values.median(),
                "Maksimum": values.max(),
            }
        )
    if rows:
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            alt="Rentang nilai telemetri selama tanggal laporan",
        )
    else:
        st.info("Tidak ada nilai numerik untuk diringkas.")


def _latest_snapshot(frame: pd.DataFrame, fields: list[str]) -> pd.DataFrame:
    rows = []
    ordered = frame.dropna(subset=["report_time"]).sort_values("report_time")
    if ordered.empty:
        return pd.DataFrame()
    latest = ordered.iloc[-1]
    for column in fields:
        if column not in latest.index or pd.isna(latest[column]):
            continue
        pass_id = latest.get("pass_id")
        rows.append(
            {
                "Parameter": FIELD_LABELS.get(column, column),
                "Nilai terakhir": str(latest[column]),
                "Waktu": latest["report_time"],
                "Pass": None if pd.isna(pass_id) else str(pass_id),
            }
        )
    return pd.DataFrame(rows)


def render_daily_report(data: pd.DataFrame) -> None:
    st.subheader("Laporan harian kondisi satelit LAPAN-A2")
    st.caption(
        "Ringkasan ini menampilkan telemetri yang tercatat, bukan diagnosis "
        "kesehatan satelit. Batas operasi dan satuan yang belum tervalidasi "
        "tidak ditafsirkan sebagai status sehat atau gangguan."
    )

    report_data = data.copy()
    report_data["report_time"] = _report_times(report_data)
    if "ground_station" not in report_data.columns:
        report_data["ground_station"] = "Tidak diketahui"
    report_data["ground_station"] = (
        report_data["ground_station"].fillna("Tidak diketahui").astype(str)
    )

    station_options = [
        "Semua stasiun",
        *sorted(report_data["ground_station"].dropna().unique()),
    ]
    station = st.sidebar.selectbox(
        "Stasiun laporan harian",
        station_options,
        key="daily_report_station",
    )
    station_data = report_data
    if station != "Semua stasiun":
        station_data = station_data[station_data["ground_station"] == station]

    future_rows = station_data[
        station_data["report_time"] > pd.Timestamp.now().normalize()
    ]
    if not future_rows.empty:
        future_dates = sorted(future_rows["report_time"].dt.date.dropna().unique())
        st.warning(
            f"Ada {len(future_rows):,} sampel bertanggal di masa depan "
            f"({', '.join(day.isoformat() for day in future_dates[:3])}). "
            "Tanggal tersebut tidak dipilih otomatis dan tetap dapat diperiksa."
        )

    available_dates = sorted(station_data["report_time"].dt.date.dropna().unique())
    if not available_dates:
        st.warning("Tidak ada timestamp valid untuk menyusun laporan harian.")
        return

    today = pd.Timestamp.now().date()
    operational_dates = [day for day in available_dates if day <= today]
    date_options = operational_dates or available_dates
    report_date = st.sidebar.selectbox(
        "Tanggal laporan",
        date_options,
        index=len(date_options) - 1,
        format_func=_format_date_id,
        key="daily_report_date",
    )

    daily = station_data[station_data["report_time"].dt.date == report_date].copy()
    if daily.empty:
        st.info("Tidak ada sampel untuk tanggal yang dipilih.")
        return
    daily = daily.sort_values("report_time")

    metric_columns = st.columns(4)
    metric_columns[0].metric(
        "Tanggal",
        _format_date_id(report_date),
        border=True,
    )
    metric_columns[1].metric(
        "Pass terpantau",
        f"{daily['pass_id'].nunique():,}",
        border=True,
    )
    metric_columns[2].metric("Sampel", f"{len(daily):,}", border=True)
    metric_columns[3].metric(
        "Jenis telemetry",
        f"{daily['telemetry_type'].nunique():,}",
        border=True,
    )
    st.caption(
        f"Rentang waktu data: {daily['report_time'].min():%H:%M:%S}–"
        f"{daily['report_time'].max():%H:%M:%S}. "
        "Waktu System Time PCU digunakan jika tersedia; selain itu memakai "
        "timestamp log."
    )

    coverage = (
        daily.groupby("telemetry_type", dropna=False)
        .agg(
            Sampel=("telemetry_type", "size"),
            Pass=("pass_id", "nunique"),
            Mulai=("report_time", "min"),
            Terakhir=("report_time", "max"),
        )
        .reset_index()
        .rename(columns={"telemetry_type": "Jenis telemetry"})
    )
    st.subheader("Cakupan data")
    st.dataframe(
        coverage,
        hide_index=True,
        alt="Jumlah sampel, pass, dan waktu pencatatan per jenis telemetry",
    )

    pcu = daily[daily["telemetry_type"].astype(str) == "PCU"]
    css_temp = daily[daily["telemetry_type"].astype(str).isin(["PCU", "LTT"])]
    acs = daily[daily["telemetry_type"].astype(str) == "ACS"]
    gps = daily[daily["telemetry_type"].astype(str) == "GPS"]

    panel_power_columns = [
        "p_sol_0_w",
        "p_sol_1_w",
        "p_sol_2_w",
        "p_sol_total_w",
    ]
    voltage_columns = [
        "u_sol_0_v",
        "u_sol_1_v",
        "u_sol_2_v",
        "u_umpb_v",
        "u_umbb_v",
        "u_vdd_v",
    ]
    panel_bus_current_columns = [
        "i_sol_0_ma",
        "i_sol_1_ma",
        "i_sol_2_ma",
        "i_umpb_ma",
    ]
    fuse_columns = [f"i_fuse_{number}_ma" for number in range(8)]
    battery_current_columns = [f"batt_{number}_ma" for number in (1, 2, 3)]
    battery_voltage_columns = [f"batt_{number}_v" for number in (1, 2, 3)]
    css_columns = [
        f"css_{axis}_{direction}_ma"
        for axis in "xyz"
        for direction in ("plus", "minus")
    ]
    temperature_columns = [
        f"temp_{axis}_{direction}_c"
        for axis in "xyz"
        for direction in ("plus", "minus")
    ] + ["temp_mid_c"]
    wheel_speed_columns = [f"wheel_{axis}_speed_rpm" for axis in ("x", "y", "z", "lpn")]
    wheel_velocity_columns = [
        f"wheel_{axis}_angular_velocity_deg_s" for axis in ("x", "y", "z", "lpn")
    ]
    wheel_temperature_columns = [
        f"wheel_{axis}_temperature_c" for axis in ("x", "y", "z", "lpn")
    ]

    power_tab, css_tab, wheel_tab, gps_tab, sample_tab = st.tabs(
        ["Daya & baterai", "CSS & temperatur", "Wheel & momentum", "GPS", "Data sampel"]
    )

    with power_tab:
        st.markdown(
            "Arus baterai positif ditandai sebagai pengisian sesuai konfirmasi "
            "pengguna; makna arus negatif tidak diasumsikan."
        )
        _render_line_chart(
            pcu,
            panel_power_columns,
            "Daya panel surya",
            "Daya yang tercatat pada tiga kanal panel surya dan totalnya",
        )
        _render_line_chart(
            pcu,
            voltage_columns + battery_voltage_columns,
            "Tegangan panel, bus, dan baterai",
            "Tegangan panel surya, bus, dan baterai per waktu",
        )
        _render_line_chart(
            pcu,
            panel_bus_current_columns,
            "Arus panel surya dan bus daya",
            "Arus pada panel surya dan bus daya PCU",
        )
        _render_line_chart(
            pcu,
            fuse_columns,
            "Arus kanal fuse PCU",
            "Arus pada kanal fuse PCU per waktu",
        )
        _render_line_chart(
            pcu,
            battery_current_columns,
            "Arus baterai",
            "Arus pada tiga kanal baterai per waktu",
        )
        latest_power = _latest_snapshot(
            pcu,
            panel_power_columns
            + voltage_columns
            + panel_bus_current_columns
            + fuse_columns
            + battery_current_columns
            + battery_voltage_columns,
        )
        if not latest_power.empty:
            st.markdown("Nilai PCU pada sampel terakhir")
            st.dataframe(
                latest_power,
                hide_index=True,
                alt="Daya dan parameter baterai pada sampel PCU terakhir",
            )
        st.markdown("Ringkasan rentang harian")
        _render_range_summary(
            pcu,
            panel_power_columns
            + voltage_columns
            + panel_bus_current_columns
            + fuse_columns
            + battery_current_columns
            + battery_voltage_columns,
        )

    with css_tab:
        _render_line_chart(
            css_temp,
            css_columns,
            "Coarse Sun Sensor",
            "Nilai kanal CSS per waktu dan sumber telemetry",
            color_column="telemetry_type",
        )
        _render_line_chart(
            css_temp,
            temperature_columns,
            "Temperatur struktur/perangkat",
            "Nilai temperatur per waktu dan sumber telemetry",
            color_column="telemetry_type",
        )
        st.markdown("Ringkasan rentang harian")
        _render_range_summary(css_temp, css_columns + temperature_columns)

    with wheel_tab:
        _render_line_chart(
            acs, wheel_speed_columns, "Kecepatan wheel", "Kecepatan rotasi wheel dalam rpm"
        )
        _render_line_chart(
            acs,
            wheel_velocity_columns,
            "Kecepatan sudut aktual",
            "Kecepatan sudut aktual tiap wheel",
        )
        _render_line_chart(
            acs,
            ["angular_momentum_raw"],
            "Angular momentum dari log ACS",
            "Nilai angular momentum yang tercatat pada log ACS; satuan belum diketahui",
        )
        st.caption(
            "Satuan angular momentum tidak tersedia pada sampel log. "
            "Temperatur -273.15 °C pada kanal wheel ditampilkan apa adanya "
            "sebagai nilai mentah, bukan ditafsirkan sebagai temperatur fisik."
        )
        wheel_state_fields = [
            field
            for axis in ("x", "y", "z", "lpn")
            for field in (
                f"wheel_{axis}_mode",
                f"wheel_{axis}_status_register",
            )
        ]
        latest_wheel_state = _latest_snapshot(acs, wheel_state_fields)
        if not latest_wheel_state.empty:
            st.markdown("Status wheel pada sampel ACS terakhir")
            st.dataframe(
                latest_wheel_state,
                hide_index=True,
                alt="Mode dan status register wheel dari sampel ACS terakhir",
            )
        st.markdown("Ringkasan rentang harian")
        _render_range_summary(
            acs,
            wheel_speed_columns
            + wheel_velocity_columns
            + wheel_temperature_columns
            + ["angular_momentum_raw"],
        )
        ltt_direction_fields = [
            "ltt_n_angmom_ra",
            "ltt_n_angmom_de",
            "ltt_n_angmom_az",
        ]
        latest_ltt_direction = _latest_snapshot(
            daily[daily["telemetry_type"].astype(str) == "LTT"],
            ltt_direction_fields,
        )
        if not latest_ltt_direction.empty:
            st.markdown("Arah/koordinat angular momentum dari LTT")
            st.dataframe(
                latest_ltt_direction,
                hide_index=True,
                alt="Koordinat arah angular momentum dari sampel LTT terakhir",
            )
            st.caption(
                "Kolom LTT ini ditampilkan sebagai koordinat arah, bukan besaran "
                "momentum. Kerangka dan satuannya masih perlu dikonfirmasi."
            )

    with gps_tab:
        _render_line_chart(
            gps,
            ["num_tracked_sat"],
            "Jumlah satelit terlacak",
            "Jumlah satelit GPS terlacak per waktu",
        )
        _render_line_chart(
            gps,
            ["pdop"],
            "GPS PDOP",
            "Nilai PDOP GPS per waktu",
        )
        gps_latest_fields = [
            "nav_status",
            "num_tracked_sat",
            "pdop",
            "x_m",
            "y_m",
            "z_m",
            "vx_mps",
            "vy_mps",
            "vz_mps",
        ]
        latest_gps = _latest_snapshot(gps, gps_latest_fields)
        if not latest_gps.empty:
            st.markdown("Nilai pada sampel GPS terakhir")
            st.dataframe(
                latest_gps,
                hide_index=True,
                alt="Status dan parameter navigasi GPS pada sampel terakhir",
            )
        st.markdown("Ringkasan rentang harian")
        _render_range_summary(
            gps,
            ["num_tracked_sat", "pdop", "x_m", "y_m", "z_m", "vx_mps", "vy_mps", "vz_mps"],
        )

    with sample_tab:
        st.dataframe(
            daily.drop(columns=["report_time"]),
            hide_index=True,
            alt="Seluruh sampel telemetry yang digunakan dalam laporan harian",
        )
        csv_bytes = daily.drop(columns=["report_time"]).to_csv(index=False).encode(
            "utf-8-sig"
        )
        st.download_button(
            "Unduh sampel harian sebagai CSV",
            data=csv_bytes,
            file_name=f"lapan_a2_{report_date:%Y%m%d}_{station.replace(' ', '_')}.csv",
            mime="text/csv",
        )
