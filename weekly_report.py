from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from io import BytesIO
from zlib import crc32

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import streamlit as st
from docx import Document
from docx.document import Document as DocumentType
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_ORIENT
from docx.shared import Inches, Pt, RGBColor
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from telemetry_time import report_times


TIMESTAMP_TOLERANCE = pd.Timedelta(days=7)
BOOTSTRAP_RESAMPLES = 2000
MIN_PASSES_FOR_BOOTSTRAP_CI = 5
WEEKLY_REPORT_MIME = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
)
MONTH_NAMES_ID = (
    "Januari", "Februari", "Maret", "April", "Mei", "Juni",
    "Juli", "Agustus", "September", "Oktober", "November", "Desember",
)

METRIC_LABELS = {
    "u_umpb_v": "Tegangan UMPB [V]",
    "i_umpb_ma": "Arus UMPB [mA]",
    "i_sol_0_ma": "Arus panel surya 1 [mA]",
    "i_sol_1_ma": "Arus panel surya 2 [mA]",
    "i_sol_2_ma": "Arus panel surya 3 [mA]",
    "angular_momentum_raw": "Angular momentum (nilai log; satuan belum diketahui)",
    "zen_diff_ra": "ZenDiff RA (satuan belum dikonfirmasi)",
    "zen_diff_de": "ZenDiff Dec (satuan belum dikonfirmasi)",
    "zen_diff_az": "ZenDiff Az (satuan belum dikonfirmasi)",
    "north_dif_y_minus_ra": "NorthDif Y- RA (satuan belum dikonfirmasi)",
    "north_dif_y_minus_de": "NorthDif Y- Dec (satuan belum dikonfirmasi)",
    "north_dif_y_minus_az": "NorthDif Y- Az (satuan belum dikonfirmasi)",
    "p_sol_0_w": "Daya panel surya 1 [W]",
    "p_sol_1_w": "Daya panel surya 2 [W]",
    "p_sol_2_w": "Daya panel surya 3 [W]",
    "p_sol_total_w": "Daya total panel surya [W]",
    "u_sol_0_v": "Tegangan panel surya 1 [V]",
    "u_sol_1_v": "Tegangan panel surya 2 [V]",
    "u_sol_2_v": "Tegangan panel surya 3 [V]",
    "u_umbb_v": "Tegangan UMBB [V]",
    "u_vdd_v": "Tegangan VDD [V]",
    "temp_x_plus_c": "Temperatur X+ [°C]",
    "temp_x_minus_c": "Temperatur X− [°C]",
    "temp_y_plus_c": "Temperatur Y+ [°C]",
    "temp_y_minus_c": "Temperatur Y− [°C]",
    "temp_z_plus_c": "Temperatur Z+ [°C]",
    "temp_z_minus_c": "Temperatur Z− [°C]",
    "temp_mid_c": "Temperatur tengah [°C]",
    "temp_aprs_c": "Temperatur APRS [°C]",
    "temp_sband_tx_c": "Temperatur pemancar S-band [°C]",
    "temp_voice_tx_c": "Temperatur pemancar voice [°C]",
    "temp_ttc_a_c": "Temperatur TTC-A [°C]",
    "temp_ttc_b_c": "Temperatur TTC-B [°C]",
    "roll_deg": "Roll [°; satuan dari nama kolom]",
    "pitch_deg": "Pitch [°; satuan dari nama kolom]",
    "yaw_deg": "Yaw [°; satuan dari nama kolom]",
    "x_m": "Posisi GPS X [m]",
    "y_m": "Posisi GPS Y [m]",
    "z_m": "Posisi GPS Z [m]",
    "vx_mps": "Kecepatan GPS X [m/s]",
    "vy_mps": "Kecepatan GPS Y [m/s]",
    "vz_mps": "Kecepatan GPS Z [m/s]",
    "num_tracked_sat": "Jumlah satelit GPS terlacak",
    "pdop": "GPS PDOP",
    "sun_x_plus_deg": "Sudut Sun Sensor X+ [unit perlu verifikasi]",
}
for _number in (1, 2, 3):
    METRIC_LABELS[f"batt_{_number}_v"] = f"Tegangan baterai {_number} [V]"
    METRIC_LABELS[f"batt_{_number}_ma"] = f"Arus baterai {_number} [mA]"
for _number in range(8):
    METRIC_LABELS[f"i_fuse_{_number}_ma"] = f"Arus fuse {_number} [mA]"

REPORT_GROUPS = (
    ("PCU", ("u_umpb_v", "i_umpb_ma")),
    ("PCU", ("i_sol_0_ma", "i_sol_1_ma", "i_sol_2_ma")),
    ("PCU", tuple(f"batt_{n}_v" for n in (1, 2, 3))),
    ("PCU", tuple(f"batt_{n}_ma" for n in (1, 2, 3))),
    ("PCU", tuple(f"i_fuse_{n}_ma" for n in range(8))),
    ("ACS", ("angular_momentum_raw",)),
    ("VAS_STS", ("zen_diff_ra", "zen_diff_de", "zen_diff_az")),
    ("VAS_STS", (
        "north_dif_y_minus_ra",
        "north_dif_y_minus_de",
        "north_dif_y_minus_az",
    )),
)

PAYLOAD_DESCRIPTIONS = {
    "PCU": (
        "Mencakup kanal tegangan/arus bus, panel surya, baterai, fuse, CSS, dan "
        "temperatur yang tersedia. Kanal pengukuran tidak dengan sendirinya "
        "menunjukkan kapasitas baterai atau pemetaan beban tiap fuse."
    ),
    "ACS": (
        "Mencakup angular momentum mentah serta kanal kecepatan, sudut, rpm, dan "
        "temperatur wheel. Makna dan satuan angular_momentum_raw belum tersedia."
    ),
    "VAS_STS": (
        "Mencakup quaternion, Euler, dan koordinat/difference STS. Interpretasi "
        "fisik membutuhkan definisi kerangka, konvensi, satuan, dan kalibrasi."
    ),
    "GPS": (
        "Mencakup posisi/kecepatan dalam kolom berakhiran satuan, jumlah satelit "
        "terlacak, serta PDOP; kualitas fix tidak disimpulkan tanpa definisi "
        "nav_status dan batas penerimaan."
    ),
    "LTT": (
        "Mencakup tabel long-term telemetry dengan kanal suhu, CSS, arus/tegangan, "
        "wheel, dan koordinat. Alias yang juga hadir sebagai kanal standar "
        "dihilangkan agar tidak dihitung dua kali."
    ),
    "CSS_CMD": (
        "Mencakup kanal CSS yang tersedia pada baris bertipe CSS_CMD. Keberadaan "
        "baris ini bukan bukti command sukses atau status operasi payload."
    ),
}

NON_MEASUREMENT_COLUMNS = {
    "pass_id", "pass_start_time", "ground_station", "source_kind", "source_file",
    "timestamp_log", "report_time", "pcu_system_time", "sts_seq_num",
    "sts_sys_time_s", "gps_week", "gps_sow_s", "gps_utc_s",
}

LTT_ALIAS_COLUMNS = {
    "ltt_t_x": "temp_x_plus_c",
    "ltt_t_y": "temp_y_plus_c",
    "ltt_t_z": "temp_z_plus_c",
    "ltt_t_mid": "temp_mid_c",
    "ltt_css_xp": "css_x_plus_ma",
    "ltt_css_xm": "css_x_minus_ma",
    "ltt_css_yp": "css_y_plus_ma",
    "ltt_css_ym": "css_y_minus_ma",
    "ltt_css_zp": "css_z_plus_ma",
    "ltt_css_zm": "css_z_minus_ma",
    "ltt_ra_xm": "ltt_xm_ra",
    "ltt_de_xm": "ltt_xm_de",
    "ltt_az_xm": "ltt_xm_az",
    "ltt_ra_ym": "ltt_ym_ra",
    "ltt_de_ym": "ltt_ym_de",
    "ltt_az_ym": "ltt_ym_az",
    "ltt_ra_zm": "ltt_zm_ra",
    "ltt_de_zm": "ltt_zm_de",
    "ltt_az_zm": "ltt_zm_az",
    "ltt_ranangmom": "ltt_n_angmom_ra",
    "ltt_denangmom": "ltt_n_angmom_de",
    "ltt_aznangmom": "ltt_n_angmom_az",
}

ASSOCIATION_PAIRS = (
    ("PCU", "batt_1_ma", "ACS", "wheel_x_speed_rpm"),
    ("PCU", "i_umpb_ma", "ACS", "angular_momentum_raw"),
    ("PCU", "p_sol_total_w", "VAS_STS", "roll_deg"),
    ("PCU", "p_sol_total_w", "VAS_STS", "pitch_deg"),
    ("PCU", "p_sol_total_w", "VAS_STS", "yaw_deg"),
)

PAYLOAD_CHARTS = {
    "PCU": (
        ("Bus voltages", ("u_umpb_v", "u_umbb_v", "u_vdd_v"), "Voltage [V]"),
        ("Solar panel currents", ("i_sol_0_ma", "i_sol_1_ma", "i_sol_2_ma"), "Current [mA]"),
        ("Battery voltages", tuple(f"batt_{n}_v" for n in (1, 2, 3)), "Voltage [V]"),
        ("Battery and UMPB currents", (
            "i_umpb_ma", "batt_1_ma", "batt_2_ma", "batt_3_ma",
        ), "Current [mA]"),
        ("Fuse currents", tuple(f"i_fuse_{n}_ma" for n in range(8)), "Current [mA]"),
        ("Temperatures", (
            "temp_x_plus_c", "temp_x_minus_c", "temp_y_plus_c",
            "temp_y_minus_c", "temp_z_plus_c", "temp_z_minus_c", "temp_mid_c",
        ), "Temperature [°C]"),
    ),
    "ACS": (
        ("Wheel speed", tuple(f"wheel_{axis}_speed_rpm" for axis in ("x", "y", "z", "lpn")), "Speed [rpm]"),
        ("Wheel angular velocity", tuple(f"wheel_{axis}_angular_velocity_deg_s" for axis in ("x", "y", "z", "lpn")), "Angular velocity [deg/s]"),
        ("Wheel temperatures", tuple(f"wheel_{axis}_temperature_c" for axis in ("x", "y", "z", "lpn")), "Temperature [°C]"),
        ("Recorded angular momentum", ("angular_momentum_raw",), "Recorded value [unit unspecified]"),
    ),
    "VAS_STS": (
        ("Attitude Euler values", ("roll_deg", "pitch_deg", "yaw_deg"), "Recorded value [check frame/convention]"),
        ("Zenith difference", ("zen_diff_ra", "zen_diff_de", "zen_diff_az"), "Recorded value [unit unspecified]"),
        ("NorthDif Y- coordinates", (
            "north_dif_y_minus_ra", "north_dif_y_minus_de", "north_dif_y_minus_az",
        ), "Recorded value [unit unspecified]"),
    ),
    "GPS": (
        ("Position coordinates", ("x_m", "y_m", "z_m"), "Position [m]"),
        ("Velocity coordinates", ("vx_mps", "vy_mps", "vz_mps"), "Velocity [m/s]"),
        ("Navigation solution indicators", ("num_tracked_sat", "pdop"), "Recorded indicator [mixed scales]"),
    ),
    "LTT": (
        ("CSS sensor channels", (
            "css_x_plus_ma", "css_x_minus_ma", "css_y_plus_ma",
            "css_y_minus_ma", "css_z_plus_ma", "css_z_minus_ma",
        ), "Current [mA]"),
        ("LTT temperature channels", (
            "temp_x_plus_c", "temp_x_minus_c", "temp_y_plus_c",
            "temp_y_minus_c", "temp_z_plus_c", "temp_z_minus_c", "temp_mid_c",
        ), "Temperature [°C]"),
        ("LTT UMPB", ("ltt_u_umpb", "ltt_i_umpb"), "Recorded value [verify units]"),
        ("LTT wheel speeds", ("ltt_xspeed", "ltt_yspeed", "ltt_zspeed"), "Recorded value [verify units]"),
    ),
    "CSS_CMD": (
        ("CSS sensor currents", (
            "css_x_plus_ma", "css_x_minus_ma", "css_y_plus_ma",
            "css_y_minus_ma", "css_z_plus_ma", "css_z_minus_ma",
        ), "Current [mA]"),
    ),
}


@dataclass
class WeeklyReportData:
    week_start: pd.Timestamp
    latest_available_time: pd.Timestamp
    current: pd.DataFrame
    previous: pd.DataFrame
    metric_summary: pd.DataFrame
    station_summary: pd.DataFrame
    association_summary: pd.DataFrame
    excluded_timestamp_rows: int


def _validated_rows(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    required = {"timestamp_log", "telemetry_type", "pass_id"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(
            f"Kolom wajib laporan mingguan tidak ditemukan: {', '.join(sorted(missing))}"
        )
    working = data.copy()
    working["report_time"] = report_times(working)
    pass_start = (
        pd.to_datetime(working["pass_start_time"], format="mixed", errors="coerce")
        if "pass_start_time" in working.columns
        else pd.Series(pd.NaT, index=working.index, dtype="datetime64[ns]")
    )
    mismatch = (
        working["report_time"].notna()
        & pass_start.notna()
        & ((working["report_time"] - pass_start).abs() > TIMESTAMP_TOLERANCE)
    )
    return working.loc[~mismatch & working["report_time"].notna()].copy(), mismatch


def available_report_weeks(data: pd.DataFrame) -> list[pd.Timestamp]:
    valid, _ = _validated_rows(data)
    if valid.empty:
        return []
    starts = valid["report_time"].dt.to_period("W-SUN").dt.start_time
    return sorted(pd.Timestamp(value) for value in starts.dropna().unique())


def _week_of_month(start: pd.Timestamp) -> int:
    _, week_number = _report_month_and_week(start)
    return week_number


def _report_month_and_week(week_start: pd.Timestamp) -> tuple[pd.Timestamp, int]:
    start = pd.Timestamp(week_start).normalize()
    dates = pd.date_range(start, start + pd.Timedelta(days=6), freq="D")
    day_counts: dict[tuple[int, int], int] = {}
    for day in dates:
        key = (day.year, day.month)
        day_counts[key] = day_counts.get(key, 0) + 1
    year, month = max(day_counts, key=day_counts.get)
    report_month = pd.Timestamp(year=year, month=month, day=1)
    first_week_start = report_month - pd.Timedelta(days=report_month.weekday())
    return report_month, (start - first_week_start).days // 7 + 1


def format_week_label(week_start: pd.Timestamp) -> str:
    start = pd.Timestamp(week_start).normalize()
    end = start + pd.Timedelta(days=6)
    report_month, week_number = _report_month_and_week(start)
    month = MONTH_NAMES_ID[report_month.month - 1]
    if start.month == end.month:
        return (
            f"{start.day:02d}–{end.day:02d} {month} {start.year} "
            f"(Minggu {week_number})"
        )
    return (
        f"{start.day:02d} {month}–{end.day:02d} "
        f"{MONTH_NAMES_ID[end.month - 1]} {end.year} (Minggu {week_number})"
    )


def latest_closed_week_index(data: pd.DataFrame, weeks: list[pd.Timestamp]) -> int:
    if not weeks:
        raise ValueError("Tidak ada minggu dengan timestamp telemetri yang valid.")
    valid, _ = _validated_rows(data)
    latest_date = valid["report_time"].max().normalize()
    closed = [
        index for index, start in enumerate(weeks)
        if start + pd.Timedelta(days=6) <= latest_date
    ]
    return closed[-1] if closed else len(weeks) - 1


def _payload_metric_columns(frame: pd.DataFrame, telemetry_type: str) -> list[str]:
    subset = frame.loc[frame["telemetry_type"].astype(str) == telemetry_type]
    columns = [
        column
        for column in subset.select_dtypes(include="number").columns
        if column not in NON_MEASUREMENT_COLUMNS and subset[column].notna().any()
    ]
    if telemetry_type == "LTT":
        columns = [
            column
            for column in columns
            if not (
                column in LTT_ALIAS_COLUMNS
                and LTT_ALIAS_COLUMNS[column] in subset.columns
                and subset[LTT_ALIAS_COLUMNS[column]].notna().any()
            )
        ]
    return columns


def _is_percent_interpretable(column: str, previous_median: float) -> bool:
    non_ratio_tokens = (
        "_ra", "_de", "_az", "roll", "pitch", "yaw", "quaternion", "temp_",
        "north_", "zenith", "zen_diff", "sat_y_", "sat_z_",
    )
    normalized_column = column.lower()
    return (
        previous_median > 0
        and normalized_column not in {"q1", "q2", "q3", "q4"}
        and not any(token in normalized_column for token in non_ratio_tokens)
    )


def _pass_medians_by_column(
    frame: pd.DataFrame,
    columns: list[str],
) -> dict[str, pd.Series]:
    available = [column for column in columns if column in frame.columns]
    if frame.empty or not available:
        return {}
    measurements = frame[available].apply(pd.to_numeric, errors="coerce")
    medians = measurements.groupby(frame["pass_id"]).median()
    return {
        column: medians[column].dropna()
        for column in available
    }


def _bootstrap_median_difference_ci(
    current: pd.Series,
    previous: pd.Series,
    seed: int,
) -> tuple[float | None, float | None]:
    if (
        len(current) < MIN_PASSES_FOR_BOOTSTRAP_CI
        or len(previous) < MIN_PASSES_FOR_BOOTSTRAP_CI
    ):
        return None, None
    random = np.random.default_rng(seed)
    current_samples = random.choice(
        current.to_numpy(),
        size=(BOOTSTRAP_RESAMPLES, len(current)),
        replace=True,
    )
    previous_samples = random.choice(
        previous.to_numpy(),
        size=(BOOTSTRAP_RESAMPLES, len(previous)),
        replace=True,
    )
    differences = np.median(current_samples, axis=1) - np.median(
        previous_samples, axis=1
    )
    lower, upper = np.quantile(differences, [0.025, 0.975])
    return float(lower), float(upper)


def _summarize_metrics(
    current: pd.DataFrame,
    previous: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    observed_types = set(current["telemetry_type"].astype(str))
    observed_types.update(previous["telemetry_type"].astype(str))
    for telemetry_type in sorted(observed_types):
        current_columns = _payload_metric_columns(current, telemetry_type)
        previous_columns = _payload_metric_columns(previous, telemetry_type)
        columns = dict.fromkeys([*current_columns, *previous_columns])
        current_payload = current.loc[
            current["telemetry_type"].astype(str) == telemetry_type
        ].sort_values("report_time")
        previous_payload = previous.loc[
            previous["telemetry_type"].astype(str) == telemetry_type
        ]
        current_medians_by_pass = _pass_medians_by_column(
            current_payload, list(columns)
        )
        previous_medians_by_pass = _pass_medians_by_column(
            previous_payload, list(columns)
        )
        for column in columns:
            current_values = (
                pd.to_numeric(current_payload[column], errors="coerce").dropna()
                if column in current_payload.columns
                else pd.Series(dtype=float)
            )
            previous_values = (
                pd.to_numeric(previous_payload[column], errors="coerce").dropna()
                if column in previous_payload.columns
                else pd.Series(dtype=float)
            )
            if current_values.empty and previous_values.empty:
                continue
            current_pass_medians = current_medians_by_pass.get(
                column, pd.Series(dtype=float)
            )
            previous_pass_medians = previous_medians_by_pass.get(
                column, pd.Series(dtype=float)
            )
            current_median = (
                current_pass_medians.median()
                if not current_pass_medians.empty
                else None
            )
            previous_median = (
                previous_pass_medians.median()
                if not previous_pass_medians.empty
                else None
            )
            change = (
                current_median - previous_median
                if current_median is not None and previous_median is not None
                else None
            )
            ci_lower, ci_upper = _bootstrap_median_difference_ci(
                current_pass_medians,
                previous_pass_medians,
                crc32(f"{telemetry_type}:{column}".encode("utf-8")),
            )
            percent = (
                change / previous_median * 100
                if change is not None
                and _is_percent_interpretable(column, previous_median)
                else None
            )
            first_value = current_values.iloc[0] if not current_values.empty else None
            last_value = current_values.iloc[-1] if not current_values.empty else None
            within_week_change = (
                last_value - first_value
                if first_value is not None and last_value is not None
                else None
            )
            first_time = (
                current_payload.loc[current_values.index[0], "report_time"]
                if not current_values.empty
                else pd.NaT
            )
            last_time = (
                current_payload.loc[current_values.index[-1], "report_time"]
                if not current_values.empty
                else pd.NaT
            )
            rows.append({
                "Payload": telemetry_type,
                "Kolom sumber": column,
                "Parameter": METRIC_LABELS.get(column, column.replace("_", " ")),
                "Sampel minggu ini": len(current_values),
                "Median minggu ini": current_median,
                "P10 minggu ini": current_values.quantile(0.10) if not current_values.empty else None,
                "P90 minggu ini": current_values.quantile(0.90) if not current_values.empty else None,
                "Minimum minggu ini": current_values.min() if not current_values.empty else None,
                "Maksimum minggu ini": current_values.max() if not current_values.empty else None,
                "Nilai awal": first_value,
                "Waktu awal": first_time,
                "Nilai akhir": last_value,
                "Waktu akhir": last_time,
                "Median minggu sebelumnya": previous_median,
                "Perubahan median": change,
                "Perubahan median [%]": percent,
                "Jumlah sampel sebelumnya": len(previous_values),
                "Perubahan awal–akhir": within_week_change,
                "Pass minggu ini": len(current_pass_medians),
                "Pass minggu sebelumnya": len(previous_pass_medians),
                "CI95% perubahan median antar-pass bawah": ci_lower,
                "CI95% perubahan median antar-pass atas": ci_upper,
            })
    return pd.DataFrame(rows).sort_values(["Payload", "Kolom sumber"]).reset_index(drop=True)


def _summarize_cross_payload_associations(
    current: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for left_type, left_column, right_type, right_column in ASSOCIATION_PAIRS:
        if left_column not in current.columns or right_column not in current.columns:
            continue
        left = (
            current.loc[current["telemetry_type"].astype(str) == left_type]
            .groupby("pass_id")[left_column]
            .apply(lambda values: pd.to_numeric(values, errors="coerce").median())
            .rename("left")
        )
        right = (
            current.loc[current["telemetry_type"].astype(str) == right_type]
            .groupby("pass_id")[right_column]
            .apply(lambda values: pd.to_numeric(values, errors="coerce").median())
            .rename("right")
        )
        paired = pd.concat([left, right], axis=1).dropna()
        rho = None
        if (
            len(paired) >= 5
            and paired["left"].nunique() > 1
            and paired["right"].nunique() > 1
        ):
            rho = paired["left"].rank().corr(paired["right"].rank())
        rows.append({
            "Payload A": left_type,
            "Parameter A": METRIC_LABELS.get(left_column, left_column),
            "Payload B": right_type,
            "Parameter B": METRIC_LABELS.get(right_column, right_column),
            "Pass berpasangan": len(paired),
            "Spearman rho antar-median pass": rho,
            "Status": (
                "Eksploratif; sampel kecil"
                if rho is not None
                else "Belum cukup variasi/pass untuk korelasi"
            ),
        })
    return pd.DataFrame(rows)


def prepare_weekly_report(
    data: pd.DataFrame,
    week_start: date | pd.Timestamp,
) -> WeeklyReportData:
    valid, mismatches = _validated_rows(data)
    start = pd.Timestamp(week_start).normalize()
    end = start + pd.Timedelta(days=7)
    previous_start = start - pd.Timedelta(days=7)
    current = valid.loc[
        valid["report_time"].ge(start) & valid["report_time"].lt(end)
    ].copy()
    previous = valid.loc[
        valid["report_time"].ge(previous_start) & valid["report_time"].lt(start)
    ].copy()
    if current.empty:
        raise ValueError(f"Tidak ada data valid untuk {format_week_label(start)}.")

    times = report_times(data)
    in_window = times.ge(start) & times.lt(end)
    if "pass_start_time" in data.columns:
        pass_start = pd.to_datetime(
            data["pass_start_time"], format="mixed", errors="coerce"
        )
        in_window |= pass_start.ge(start) & pass_start.lt(end)
    excluded = int((mismatches & in_window).sum())

    stations = current.copy()
    if "ground_station" not in stations.columns:
        stations["ground_station"] = "Tidak diketahui"
    stations["ground_station"] = (
        stations["ground_station"].fillna("Tidak diketahui").astype(str).str.strip()
    )
    stations.loc[stations["ground_station"] == "", "ground_station"] = "Tidak diketahui"
    station_summary = (
        stations.groupby("ground_station", dropna=False)
        .agg(Pass=("pass_id", "nunique"), Sampel=("pass_id", "size"))
        .reset_index()
        .rename(columns={"ground_station": "Ground station"})
    )
    return WeeklyReportData(
        start,
        valid["report_time"].max(),
        current,
        previous,
        _summarize_metrics(current, previous),
        station_summary,
        _summarize_cross_payload_associations(current),
        excluded,
    )


def _chart(
    frame: pd.DataFrame,
    columns: tuple[str, ...],
    title: str,
    y_label: str,
) -> BytesIO | None:
    available = [
        column for column in columns
        if column in frame.columns
        and pd.to_numeric(frame[column], errors="coerce").notna().any()
    ]
    if not available:
        return None
    chart = frame[["report_time", *available]].copy().sort_values("report_time")
    figure = Figure(figsize=(10.5, 4.5), constrained_layout=True)
    canvas = FigureCanvasAgg(figure)
    axis = figure.add_subplot(1, 1, 1)
    for column in available:
        axis.plot(
            chart["report_time"],
            pd.to_numeric(chart[column], errors="coerce"),
            marker="o",
            markersize=3,
            linewidth=1.5,
            label=METRIC_LABELS.get(column, column),
        )
    axis.set_title(title)
    axis.set_ylabel(y_label)
    axis.set_xlabel("Tanggal")
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    axis.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    axis.grid(axis="y", alpha=0.25)
    if len(available) > 1:
        axis.legend(loc="best", ncol=2, fontsize=8)
    output = BytesIO()
    canvas.print_png(output)
    figure.clear()
    output.seek(0)
    return output


def _add_summary_table(document: DocumentType, frame: pd.DataFrame) -> None:
    if frame.empty:
        document.add_paragraph("Tidak ada nilai parameter pada periode laporan.")
        return
    table = document.add_table(rows=1, cols=10)
    table.style = "Light Shading Accent 1"
    for cell, label in zip(
        table.rows[0].cells,
        (
            "Parameter", "Sampel", "Pass kini/lalu", "P10–P90", "Min–maks",
            "Median/pass kini", "Median/pass lalu", "Δ median/pass [95% CI]",
            "Δ [%]", "Awal → akhir",
        ),
    ):
        cell.text = label
    for row in frame.itertuples(index=False):
        cells = table.add_row().cells
        first_date = row[10].strftime("%d/%m") if pd.notna(row[10]) else ""
        last_date = row[12].strftime("%d/%m") if pd.notna(row[12]) else ""
        first_value = _format_number(row[9])
        last_value = _format_number(row[11])
        endpoints = (
            f"{first_value} ({first_date}) → {last_value} ({last_date})"
            if first_value != "—" or last_value != "—"
            else "—"
        )
        percent = row[15]
        ci_lower = row[20]
        ci_upper = row[21]
        ci_text = (
            f"[{_format_number(ci_lower)}, {_format_number(ci_upper)}]"
            if ci_lower is not None
            and ci_upper is not None
            and not pd.isna(ci_lower)
            and not pd.isna(ci_upper)
            else "—"
        )
        values = (
            row[0],
            str(row[3]),
            f"{row[18]}/{row[19]}",
            f"{_format_number(row[5])}–{_format_number(row[6])}",
            f"{_format_number(row[7])}–{_format_number(row[8])}",
            _format_number(row[4]),
            _format_number(row[13]),
            f"{_format_number(row[14])} {ci_text}",
            f"{percent:+.2f}%" if percent is not None and not pd.isna(percent) else "—",
            endpoints,
        )
        for cell, value in zip(cells, values):
            cell.text = value
            for paragraph in cell.paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(7)


def _format_number(value: object) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{float(value):,.4g}"


def _add_payload_analysis(
    document: DocumentType,
    report: WeeklyReportData,
    telemetry_type: str,
) -> None:
    payload_rows = report.metric_summary.loc[
        report.metric_summary["Payload"] == telemetry_type
    ]
    current_rows = payload_rows.loc[payload_rows["Sampel minggu ini"] > 0]
    current_payload = report.current.loc[
        report.current["telemetry_type"].astype(str) == telemetry_type
    ]
    if current_payload.empty:
        return
    document.add_heading(telemetry_type, level=2)
    document.add_paragraph(
        PAYLOAD_DESCRIPTIONS.get(
            telemetry_type,
            "Jenis telemetry belum didokumentasikan secara semantik; kanal numerik "
            "ditampilkan sesuai nama kolom dan tidak diberi interpretasi unit/fungsi.",
        )
    )
    document.add_paragraph(
        f"Pada periode ini tercatat {len(current_payload):,} baris "
        f"{telemetry_type} dari {current_payload['pass_id'].nunique():,} pass; "
        f"{len(current_rows)} kanal numerik memiliki sampel valid."
    )
    ratio_changes = current_rows.dropna(subset=["Perubahan median [%]"])
    if not ratio_changes.empty:
        largest = ratio_changes.assign(
            _magnitude=ratio_changes["Perubahan median [%]"].abs()
        ).nlargest(4, "_magnitude")
        notes = []
        for row in largest.itertuples(index=False):
            direction = "naik" if row[15] > 0 else "turun" if row[15] < 0 else "tetap"
            notes.append(
                f"{row[2]} {direction} {abs(row[15]):.2f}% pada median antar-pass "
                f"({row[13]:,.4g} → {row[4]:,.4g}; "
                f"{row[18]}/{row[19]} pass kini/lalu)"
            )
        document.add_paragraph(
            "Perubahan median rasio yang paling menonjol: " + "; ".join(notes) + "."
        )
    elif report.previous.empty or current_rows["Jumlah sampel sebelumnya"].sum() == 0:
        document.add_paragraph(
            "Tidak ada pembanding valid dari minggu sebelumnya; nilai tetap "
            "dirinci pada tabel tanpa menyimpulkan perubahan."
        )
    else:
        document.add_paragraph(
            "Kanal yang tersedia didominasi nilai bertanda, sudut, atau baseline "
            "nol; persentase perubahan tidak ditafsirkan. Gunakan perubahan median "
            "absolut dan rentang pada tabel."
        )
    for chart_title, columns, unit in PAYLOAD_CHARTS.get(telemetry_type, ()):
        chart_image = _chart(current_payload, columns, chart_title, unit)
        if chart_image is not None:
            document.add_picture(chart_image, width=Inches(6.7))
    _add_summary_table(document, current_rows)


def build_weekly_report_docx(report: WeeklyReportData) -> bytes:
    document = Document()
    section = document.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width = Inches(11)
    section.page_height = Inches(8.5)
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.65)
    section.left_margin = Inches(0.7)
    section.right_margin = Inches(0.7)
    document.styles["Normal"].font.name = "Arial"
    document.styles["Normal"].font.size = Pt(10)
    document.styles["Normal"].font.color.rgb = RGBColor(35, 45, 60)

    title = document.add_heading("LAPAN A2 Telemetry Report", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    start = report.week_start.date()
    end = (report.week_start + pd.Timedelta(days=6)).date()
    subtitle = document.add_paragraph(
        f"Date: {start:%d/%m/%Y} – {end:%d/%m/%Y}"
        + (
            f" (parsial; data hingga "
            f"{report.latest_available_time:%d/%m/%Y})"
            if report.latest_available_time.normalize() < pd.Timestamp(end)
            else ""
        ),
        style="Subtitle",
    )
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER

    observed_start = report.current["report_time"].min()
    observed_end = report.current["report_time"].max()
    observed_days = report.current["report_time"].dt.normalize().nunique()
    document.add_heading("Ringkasan periode", level=1)
    document.add_paragraph(
        f"Periode ini mencakup {report.current['pass_id'].nunique():,} pass dan "
        f"{len(report.current):,} baris telemetry valid; periode sebelumnya mencakup "
        f"{report.previous['pass_id'].nunique():,} pass dan "
        f"{len(report.previous):,} baris valid. Ringkasan parameter menggunakan median."
    )
    document.add_paragraph(
        f"Rentang observasi aktual: {observed_start:%d/%m/%Y} sampai "
        f"{observed_end:%d/%m/%Y}, pada {observed_days} tanggal observasi."
    )
    document.add_paragraph(
        f"{report.excluded_timestamp_rows:,} baris dengan timestamp berbeda lebih "
        "dari tujuh hari dari waktu awal pass dikecualikan."
    )
    document.add_paragraph(
        "Metode: tiap jenis telemetry dianalisis terpisah. P10/P90, minimum, "
        "maksimum, nilai awal/akhir, dan jumlah sampel menggambarkan pembacaan "
        "telemetry yang terekam. Untuk membandingkan minggu, setiap kanal terlebih "
        "dahulu diringkas menjadi median per pass, lalu dihitung median antar-pass "
        "agar pass dengan lebih banyak baris tidak mendominasi. Selisih median "
        "antar-pass adalah ukuran efek robust dalam satuan kanal; persentase hanya "
        "ditampilkan bila bermakna. Interval bootstrap persentil 95% dihitung dari "
        "pass sebagai unit resampling bila kedua minggu masing-masing memiliki "
        f"sedikitnya {MIN_PASSES_FOR_BOOTSTRAP_CI} pass; interval tetap eksploratif "
        "karena sampel mingguan kecil dan pass berurutan dapat berkorelasi. "
        "Kanal LTT yang merupakan alias dari kolom baku tidak dihitung ulang."
    )
    document.add_paragraph(
        "Interpretasi komunikasi mengikuti prinsip umum arsitektur dan link satelit "
        "[1, 2]: pointing antena dapat memengaruhi gain ke arah stasiun dan daya "
        "terima, tetapi telemetri attitude saja bukan ukuran kualitas link. CSV ini "
        "tidak menyediakan pointing antena, EIRP, RSSI/C/N0, BER, atau frame loss. "
        "Pembacaan daya/ADCS juga tidak menetapkan kausalitas tanpa timestamp "
        "tersinkron, pemetaan subsistem, batas normal, dan kalibrasi."
    )

    document.add_heading("Perubahan utama vs minggu sebelumnya", level=2)
    comparable = report.metric_summary.dropna(
        subset=[
            "Median minggu ini",
            "Median minggu sebelumnya",
            "Perubahan median [%]",
        ]
    )
    if report.previous.empty or comparable.empty:
        document.add_paragraph(
            "Data parameter yang sebanding dari minggu sebelumnya tidak tersedia."
        )
    else:
        largest = comparable.assign(
            _magnitude=comparable["Perubahan median [%]"].abs()
        ).nlargest(3, "_magnitude")
        for row in largest.itertuples(index=False):
            direction = "naik" if row[15] > 0 else "turun" if row[15] < 0 else "tetap"
            ci_text = (
                f"95% CI selisih {_format_number(row[20])} hingga "
                f"{_format_number(row[21])}"
                if pd.notna(row[20]) and pd.notna(row[21])
                else (
                    "95% CI tidak dihitung karena jumlah pass kurang dari "
                    f"{MIN_PASSES_FOR_BOOTSTRAP_CI}"
                )
            )
            document.add_paragraph(
                f"Median antar-pass {row[2]} pada {row[0]} {direction} "
                f"{abs(row[15]):.2f}% "
                f"({_format_number(row[13])} menjadi {_format_number(row[4])}; "
                f"{row[18]} pass kini vs {row[19]} pass sebelumnya; "
                f"{ci_text}).",
                style="List Bullet",
            )
    document.add_paragraph(
        "Perubahan bersifat deskriptif, bukan penilaian kesehatan satelit. "
        "Interval yang tidak ditampilkan berarti jumlah pass pada salah satu minggu "
        f"kurang dari {MIN_PASSES_FOR_BOOTSTRAP_CI}; persentase hanya dihitung jika "
        "median minggu sebelumnya positif. Perubahan absolut tetap ditampilkan "
        "untuk nilai nol atau bertanda."
    )

    document.add_heading("POWER", level=1)
    document.add_paragraph(
        "Tegangan bus, arus bus, pembangkitan panel, baterai, arus fuse, CSS, dan "
        "kanal termal dibaca bersama sebagai indikator neraca daya dan distribusi beban. "
        "Perubahan pada satu kanal dapat konsisten dengan variasi beban subsistem, "
        "paparan Matahari, atau kondisi operasi; CSV tidak memuat pemetaan fuse ke "
        "beban, state of charge terkalibrasi, maupun status operasi pemancar. Karena "
        "itu penyebab dan dampak ke perangkat lain tidak ditetapkan hanya dari tren [2]."
    )
    _add_payload_analysis(document, report, "PCU")
    _add_payload_analysis(document, report, "LTT")
    _add_payload_analysis(document, report, "CSS_CMD")

    document.add_heading("ADCS", level=1)
    document.add_paragraph(
        "ACS wheel dan momentum mentah menunjukkan telemetri aktuator/gerak yang "
        "tersedia; VAS_STS mencatat attitude/quaternion dan koordinat STS; GPS memberi "
        "posisi/kecepatan dalam kolom yang tersedia. Secara teknis attitude dapat "
        "mengubah geometri panel terhadap Matahari dan arah antena terhadap stasiun, "
        "sementara aktuasi dapat memakai daya. Namun perhitungan efek perlu kerangka "
        "attitude, vektor Matahari, pola/arah antena, pemetaan beban, dan ukuran link "
        "RF yang tidak tersedia pada CSV [2, 3]."
    )
    _add_payload_analysis(document, report, "ACS")
    _add_payload_analysis(document, report, "VAS_STS")
    _add_payload_analysis(document, report, "GPS")
    other_types = sorted(
        set(report.current["telemetry_type"].dropna().astype(str))
        - {"PCU", "LTT", "CSS_CMD", "ACS", "VAS_STS", "GPS"}
    )
    if other_types:
        document.add_heading("Payload telemetry lainnya", level=1)
        for telemetry_type in other_types:
            _add_payload_analysis(document, report, telemetry_type)

    document.add_heading("Keterkaitan antar-payload", level=1)
    document.add_paragraph(
        "Tabel asosiasi di bawah membandingkan median tiap payload per pass, bukan "
        "sampel yang tersinkron pada timestamp yang sama. Spearman rho hanya "
        "ditampilkan jika terdapat sedikitnya lima pass bersama dan variasi pada "
        "kedua kanal. Nilai ini bersifat eksploratif; ukuran sampel kecil, perubahan "
        "mode/pass, jeda telemetry, atau pengaruh faktor ketiga dapat menghasilkan "
        "asosiasi semu. Nilai rho bukan bukti sebab-akibat atau bukti satu payload "
        "mengendalikan payload lain."
    )
    if report.association_summary.empty:
        document.add_paragraph(
            "Tidak ada pasangan kanal antar-payload yang dapat diuji pada periode ini."
        )
    else:
        association_table = document.add_table(rows=1, cols=5)
        association_table.style = "Light Shading Accent 1"
        for cell, label in zip(
            association_table.rows[0].cells,
            ("Payload A / parameter", "Payload B / parameter", "Pass bersama",
             "Spearman rho", "Status"),
        ):
            cell.text = label
        for row in report.association_summary.itertuples(index=False):
            cells = association_table.add_row().cells
            rho = row[5]
            values = (
                f"{row[0]} / {row[1]}",
                f"{row[2]} / {row[3]}",
                str(row[4]),
                f"{rho:+.3f}" if rho is not None and not pd.isna(rho) else "—",
                row[6],
            )
            for cell, value in zip(cells, values):
                cell.text = value
                for paragraph in cell.paragraphs:
                    for run in paragraph.runs:
                        run.font.size = Pt(8)
    document.add_heading("Mekanisme teknis yang perlu diuji", level=2)
    for mechanism in (
        "PCU ↔ ACS: arus bus/baterai dan arus fuse berpotensi berubah saat beban aktuator "
        "berubah. Untuk menguji dampaknya diperlukan pemetaan fuse ke perangkat, "
        "telemetri daya wheel/motor, timestamp sinkron, dan pembandingan pada mode operasi sama.",
        "PCU ↔ attitude/CSS: orientasi satelit dapat mengubah sudut datang Matahari dan "
        "mempengaruhi arus panel. Validasi memerlukan konfigurasi sumbu panel, vektor "
        "Matahari/orbit, keadaan eclipse, dan kalibrasi kanal CSS; arah pengaruh tidak "
        "ditentukan dari data saat ini.",
        "ADCS ↔ komunikasi: pointing dapat mempengaruhi arah antena dan link margin. "
        "Dataset ini tidak memuat pointing antena, EIRP, RSSI/C/N0, BER, atau frame loss; "
        "karena itu kualitas komunikasi tidak dapat disimpulkan dari attitude saja.",
        "Daya ↔ temperatur: disipasi beban dapat berhubungan dengan temperatur, tetapi "
        "respons termal memiliki jeda. Sensor/lokasi termal, kalibrasi, temperatur "
        "lingkungan, dan sinkronisasi diperlukan sebelum menyimpulkan hubungan.",
    ):
        document.add_paragraph(mechanism, style="List Bullet")

    document.add_heading("GS USAGE", level=1)
    document.add_paragraph(
        "CSV ini tidak memuat status command sukses/gagal. Persentase command "
        "success/unsuccess tidak dapat dihitung dan tidak disimpulkan dari jumlah "
        "pass atau sampel telemetry."
    )
    document.add_paragraph("Cakupan pass telemetry per ground station:")
    table = document.add_table(rows=1, cols=3)
    table.style = "Light Shading Accent 1"
    for cell, label in zip(table.rows[0].cells, ("Ground station", "Pass", "Sampel")):
        cell.text = label
    for row in report.station_summary.itertuples(index=False, name=None):
        for cell, value in zip(table.add_row().cells, row):
            cell.text = str(value)
    document.add_paragraph(
        "Jumlah pass dan sampel hanya menggambarkan cakupan data yang terekam, "
        "bukan jumlah command atau tingkat keberhasilan stasiun."
    )

    document.add_heading("Metode, batasan, dan rujukan", level=1)
    document.add_paragraph(
        "Analisis ini mendeskripsikan data yang terekam dan membandingkan median "
        "antar-minggu. P10/P90 membantu menunjukkan sebaran; nilai minimum/maksimum "
        "dilaporkan sebagai rentang teramati, bukan otomatis sebagai anomali. "
        "Tidak ada ambang batas operasional LAPAN A2 yang disediakan, sehingga "
        "laporan tidak memberi label sehat/gagal atau menetapkan tindakan operasi."
    )
    references = (
        "[1] Timothy Pratt, Charles W. Bostian, dan Jeremy E. Allnutt, "
        "Satellite Communications, edisi ke-2. John Wiley & Sons, 2003. "
        "ISBN 9780471429128. https://archive.org/details/satellitecommuni0000timo_2ed",
        "[2] NASA, State-of-the-Art of Small Spacecraft Technology, 2026 edition "
        "(Power, Guidance Navigation & Control, Communications, Ground Data Systems "
        "and Mission Operations): https://www.nasa.gov/smallsat-institute/sst-soa/",
        "[3] NASA, Systems Engineering Handbook, §2.0, Fundamentals of Systems "
        "Engineering (2025), §4.0, System Design Processes "
        "(2023), dan §6.0, Crosscutting Technical Management (2023): "
        "https://www.nasa.gov/reference/2-0-fundamentals-of-systems-engineering/ ; "
        "https://www.nasa.gov/reference/4-0-system-design-processes/ ; "
        "https://www.nasa.gov/reference/6-0-crosscutting-technical-management/",
    )
    for reference in references:
        document.add_paragraph(reference, style="List Number")
    document.add_paragraph(
        "Buku [1] digunakan sebagai rujukan konseptual komunikasi satelit, bukan "
        "spesifikasi LAPAN A2; tidak ada kutipan langsung atau klaim nomor bab/halaman. "
        "Metadata edisi, penerbit, tahun, dan ISBN dicocokkan dengan rekaman "
        "bibliografi. Prinsip umum tidak menggantikan data RF, batas desain, atau "
        "kalibrasi spesifik satelit."
    )

    output = BytesIO()
    document.save(output)
    return output.getvalue()


def weekly_report_filename(week_start: pd.Timestamp) -> str:
    report_month, week_number = _report_month_and_week(pd.Timestamp(week_start))
    return (
        f"LAPAN_A2_Telemetry_Report_{report_month:%Y%m}_"
        f"Week_{week_number}.docx"
    )


def render_weekly_report(data: pd.DataFrame) -> None:
    st.subheader("Laporan mingguan telemetri")
    st.caption(
        "Laporan mengikuti struktur POWER, ADCS, dan GS Usage pada contoh. "
        "Minggu dihitung Senin–Minggu dan dibandingkan dengan minggu sebelumnya."
    )
    weeks = available_report_weeks(data)
    if not weeks:
        st.info("Tidak ada timestamp telemetri valid untuk dibuatkan laporan.")
        return
    valid, _ = _validated_rows(data)
    latest_date = valid["report_time"].max().normalize()
    selected_week = st.selectbox(
        "Minggu laporan",
        options=weeks,
        index=latest_closed_week_index(data, weeks),
        format_func=lambda week: (
            format_week_label(week)
            + (
                " (parsial)"
                if pd.Timestamp(week) + pd.Timedelta(days=6) > latest_date
                else ""
            )
        ),
        key="weekly_report_week",
    )
    report = prepare_weekly_report(data, selected_week)
    first, second, third = st.columns(3)
    first.metric("Pass teramati", f"{report.current['pass_id'].nunique():,}", border=True)
    second.metric("Baris telemetry valid", f"{len(report.current):,}", border=True)
    third.metric(
        "Timestamp anomali dikecualikan",
        f"{report.excluded_timestamp_rows:,}",
        border=True,
    )
    observed_start = report.current["report_time"].min()
    observed_end = report.current["report_time"].max()
    observed_days = report.current["report_time"].dt.normalize().nunique()
    st.caption(
        f"Rentang observasi aktual: {observed_start:%d/%m/%Y}–"
        f"{observed_end:%d/%m/%Y} ({observed_days} tanggal observasi)."
    )
    st.markdown("Analisis terperinci setiap payload")
    if report.metric_summary.empty:
        st.info("Tidak ada kanal numerik yang valid pada minggu ini.")
    else:
        payload_options = sorted(report.metric_summary["Payload"].unique())
        selected_payload = st.selectbox(
            "Payload yang ditampilkan",
            payload_options,
            key="weekly_report_payload",
        )
        visible_metrics = report.metric_summary.loc[
            report.metric_summary["Payload"] == selected_payload,
            [
                "Parameter",
                "Sampel minggu ini",
                "Pass minggu ini",
                "Pass minggu sebelumnya",
                "P10 minggu ini",
                "Median minggu ini",
                "P90 minggu ini",
                "Minimum minggu ini",
                "Maksimum minggu ini",
                "Median minggu sebelumnya",
                "Perubahan median",
                "CI95% perubahan median antar-pass bawah",
                "CI95% perubahan median antar-pass atas",
                "Perubahan median [%]",
                "Nilai awal",
                "Nilai akhir",
            ],
        ].rename(columns={
            "Median minggu ini": "Median antar-pass minggu ini",
            "Median minggu sebelumnya": "Median antar-pass minggu sebelumnya",
            "Perubahan median": "Perubahan median antar-pass",
            "CI95% perubahan median antar-pass bawah": "CI95% bawah",
            "CI95% perubahan median antar-pass atas": "CI95% atas",
        })
        st.caption(
            "Pembanding menggunakan median per pass lalu median antar-pass agar "
            "pass dengan lebih banyak sampel tidak mendominasi. CI bootstrap 95% "
            f"hanya dihitung jika masing-masing minggu memiliki minimal "
            f"{MIN_PASSES_FOR_BOOTSTRAP_CI} pass."
        )
        st.dataframe(
            visible_metrics,
            hide_index=True,
            alt=f"Analisis seluruh kanal numerik payload {selected_payload}",
        )
    if not report.association_summary.empty:
        st.markdown("Asosiasi antar-payload per pass (eksploratif)")
        st.dataframe(
            report.association_summary,
            hide_index=True,
            alt="Asosiasi Spearman antar-median payload per pass",
        )
    st.markdown("Cakupan pass per ground station")
    st.dataframe(
        report.station_summary,
        hide_index=True,
        alt="Jumlah pass dan sampel telemetry per ground station",
    )
    st.info(
        "Status keberhasilan command tidak tersedia pada CSV. Laporan tidak "
        "menghitung success/unsuccess dari pass atau sampel telemetry."
    )
    st.download_button(
        "Unduh laporan Word",
        data=build_weekly_report_docx(report),
        file_name=weekly_report_filename(report.week_start),
        mime=WEEKLY_REPORT_MIME,
        key="weekly_report_download",
        icon=":material/download:",
        on_click="ignore",
    )
