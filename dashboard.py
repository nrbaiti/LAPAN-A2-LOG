from __future__ import annotations

import io
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from daily_report import render_daily_report
from test import latest_source_month, update_csv_with_new_files
from weekly_analysis import build_weekly_summary


st.set_page_config(page_title="LAPAN-A2 Telemetry", layout="wide")

DATA_PATH = Path(__file__).resolve().parent / "parsed_output" / "all_passes_telemetry.csv"
PROJECT_ROOT = Path(__file__).resolve().parent
SOURCE_DATA_PATH = latest_source_month(PROJECT_ROOT) or (
    PROJECT_ROOT
    / str(date.today().year)
    / date.today().strftime("%Y%m")
)
ALL_PASSES = "Semua pass"
ALL_STATIONS = "Semua ground station"

DISPLAY_NAMES = {
    "p_sol_0_w": "Daya Panel 1 (indeks 0) [W]",
    "p_sol_1_w": "Daya Panel 2 (indeks 1) [W]",
    "p_sol_2_w": "Daya Panel 3 (indeks 2) [W]",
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
    "roll_deg": "Roll [°]",
    "pitch_deg": "Pitch [°]",
    "yaw_deg": "Yaw [°]",
    "euler_sts_ra": "Euler STS RA",
    "euler_sts_de": "Euler STS Dec",
    "euler_sts_az": "Euler STS Az",
}
for battery_number in (1, 2, 3):
    DISPLAY_NAMES[f"batt_{battery_number}_ma"] = f"Baterai {battery_number} arus [mA]"
    DISPLAY_NAMES[f"batt_{battery_number}_v"] = f"Baterai {battery_number} tegangan [V]"

POWER_COLUMNS = ["p_sol_0_w", "p_sol_1_w", "p_sol_2_w"]
CSS_COLUMNS = [
    "css_x_plus_ma",
    "css_x_minus_ma",
    "css_y_plus_ma",
    "css_y_minus_ma",
    "css_z_plus_ma",
    "css_z_minus_ma",
]
TEMPERATURE_COLUMNS = [
    "temp_x_plus_c",
    "temp_x_minus_c",
    "temp_y_plus_c",
    "temp_y_minus_c",
    "temp_z_plus_c",
    "temp_z_minus_c",
]
PANEL_BATTERY_PAIRS = [
    (
        number,
        POWER_COLUMNS[number - 1],
        f"batt_{number}_ma",
        f"batt_{number}_v",
    )
    for number in (1, 2, 3)
]
COORDINATE_GROUPS = {
    "Euler STS": "euler_sts",
    "Sat Y-": "sat_y_minus",
    "Sat Z-": "sat_z_minus",
    "North_AM": "north_am",
    "NorthDif Y-": "north_dif_y_minus",
    "Zenith": "zenith",
    "ZenDiff": "zen_diff",
    "LTT X-M": "ltt_xm",
    "LTT Y-M": "ltt_ym",
    "LTT Z-M": "ltt_zm",
    "LTT N AngMom": "ltt_n_angmom",
}
for coordinate_name, coordinate_prefix in COORDINATE_GROUPS.items():
    for coordinate_axis, axis_label in (("ra", "RA"), ("de", "Dec"), ("az", "Az")):
        DISPLAY_NAMES[f"{coordinate_prefix}_{coordinate_axis}"] = (
            f"{coordinate_name} {axis_label} (satuan/kerangka perlu konfirmasi)"
        )


def pairwise_stats(frame: pd.DataFrame, x_column: str, y_column: str) -> dict:
    pairs = frame[[x_column, y_column]].apply(pd.to_numeric, errors="coerce").dropna()
    result = {"n": len(pairs), "pearson": None, "spearman": None}
    if len(pairs) >= 3 and x_column != y_column:
        pearson = pairs[x_column].corr(pairs[y_column], method="pearson")
        ranked_pairs = pairs.rank(method="average")
        spearman = ranked_pairs[x_column].corr(
            ranked_pairs[y_column], method="pearson"
        )
        result["pearson"] = None if pd.isna(pearson) else pearson
        result["spearman"] = None if pd.isna(spearman) else spearman
    return result


def correlations_by_pass(
    frame: pd.DataFrame,
    x_column: str,
    y_column: str,
    minimum_points: int,
) -> pd.DataFrame:
    results = []
    for pass_id, group in frame.groupby("pass_id"):
        stats = pairwise_stats(group, x_column, y_column)
        if stats["n"] >= minimum_points and stats["spearman"] is not None:
            results.append(
                {
                    "pass_id": pass_id,
                    "n": stats["n"],
                    "Pearson r": stats["pearson"],
                    "Spearman rho": stats["spearman"],
                }
            )
    return pd.DataFrame(results)


def matching_timestamp(frame: pd.DataFrame) -> pd.Series:
    if "pcu_system_time" in frame.columns:
        exact_pcu_time = frame["pcu_system_time"].astype("string").str.slice(0, 19)
        parsed_pcu_time = pd.to_datetime(
            exact_pcu_time,
            format="%Y-%m-%d %H:%M:%S",
            errors="coerce",
        )
        return parsed_pcu_time.fillna(frame["timestamp_log"]).astype("datetime64[ns]")
    return pd.to_datetime(frame["timestamp_log"]).astype("datetime64[ns]")


def combine_ltt_and_pcu(
    ltt_frame: pd.DataFrame,
    pcu_frame: pd.DataFrame,
) -> pd.DataFrame:
    if ltt_frame.empty:
        return pcu_frame.copy()
    ltt_passes = set(ltt_frame["pass_id"].dropna().astype(str))
    pcu_fallback = pcu_frame[
        ~pcu_frame["pass_id"].astype(str).isin(ltt_passes)
    ]
    return pd.concat([ltt_frame, pcu_fallback], ignore_index=True, sort=False)


@st.cache_data(show_spinner="Membaca CSV...")
def load_csv(contents: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(contents))


st.title("Dashboard Telemetri LAPAN-A2")
st.caption("Eksplorasi telemetri LAPAN-A2 berdasarkan pass atau laporan harian.")

uploaded_file = st.sidebar.file_uploader("Unggah CSV telemetry", type=["csv"])
st.sidebar.caption(f"Folder log/LTT bulan terbaru: {SOURCE_DATA_PATH}")
if not SOURCE_DATA_PATH.is_dir():
    st.sidebar.warning(
        "Folder data bulan ini belum ditemukan. Buat folder sesuai path di atas "
        "dan letakkan file log/LTT di dalamnya sebelum memperbarui."
    )
if st.sidebar.button(
    "Perbarui data terbaru",
    disabled=uploaded_file is not None or not SOURCE_DATA_PATH.is_dir(),
    help=(
        "Pindai file log/LTT pada folder bulan terbaru dan tambahkan sampelnya ke CSV. "
        "Nama file yang sudah tercatat dilewati; untuk memperbarui file lama, "
        "jalankan parser penuh dengan `python test.py`."
    ),
    key="refresh_telemetry_data",
):
    try:
        with st.spinner("Memindai dan memproses file log/LTT baru..."):
            scanned_files, added_rows, total_rows = update_csv_with_new_files(
                str(SOURCE_DATA_PATH),
                str(DATA_PATH),
            )
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        st.sidebar.error(f"Data gagal diperbarui: {exc}")
    else:
        if scanned_files == 0:
            st.sidebar.info("Tidak ada file log/LTT baru di folder bulan ini.")
        elif added_rows == 0:
            st.sidebar.warning(
                f"{scanned_files} file baru dipindai, tetapi tidak ada sampel "
                "telemetry yang berhasil ditambahkan."
            )
        else:
            st.sidebar.success(
                f"{added_rows:,} sampel ditambahkan dari {scanned_files} file baru. "
                f"Total: {total_rows:,} sampel."
            )

if uploaded_file is not None:
    csv_contents = uploaded_file.getvalue()
elif DATA_PATH.exists():
    csv_contents = DATA_PATH.read_bytes()
    st.sidebar.caption(f"Menggunakan: {DATA_PATH.name}")
    st.sidebar.caption(
        "Terakhir diperbarui: "
        f"{datetime.fromtimestamp(DATA_PATH.stat().st_mtime):%d-%m-%Y %H:%M}"
    )
else:
    st.info("CSV default belum ditemukan. Unggah all_passes_telemetry.csv untuk mulai.")
    st.stop()

try:
    data = load_csv(csv_contents)
except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
    st.error(f"CSV tidak dapat dibaca: {exc}")
    st.stop()

required_columns = {"timestamp_log", "telemetry_type", "pass_id"}
missing_columns = required_columns.difference(data.columns)
if missing_columns:
    st.error(f"Kolom wajib tidak ditemukan: {', '.join(sorted(missing_columns))}")
    st.stop()

data["timestamp_log"] = pd.to_datetime(data["timestamp_log"], format="mixed", errors="coerce")
invalid_timestamps = int(data["timestamp_log"].isna().sum())
if invalid_timestamps:
    st.warning(
        f"{invalid_timestamps} baris memiliki timestamp yang tidak terbaca. "
        "Baris tersebut tidak disertakan dalam grafik berbasis waktu."
    )

if "ground_station" not in data.columns:
    data["ground_station"] = "Tidak diketahui"
data["ground_station"] = (
    data["ground_station"].fillna("Tidak diketahui").astype(str).str.strip()
)
data.loc[data["ground_station"] == "", "ground_station"] = "Tidak diketahui"

selected_page = st.sidebar.segmented_control(
    "Tampilan",
    ["Analisis per pass", "Laporan harian"],
    default="Analisis per pass",
    key="dashboard_page",
)
if selected_page == "Laporan harian":
    render_daily_report(data)
    st.stop()

station_options = [
    ALL_STATIONS,
    *sorted(data["ground_station"].dropna().unique()),
]
selected_station = st.sidebar.selectbox("Ground station", station_options)
station_scope = data.copy()
if selected_station != ALL_STATIONS:
    station_scope = station_scope[
        station_scope["ground_station"] == selected_station
    ]

pass_rows = station_scope[
    ["pass_id", "ground_station", "timestamp_log"]
].dropna(subset=["pass_id"]).drop_duplicates()
pass_rows = pass_rows.sort_values(
    ["ground_station", "timestamp_log", "pass_id"], na_position="last"
)
pass_ids = pass_rows["pass_id"].astype(str).drop_duplicates().tolist()
pass_options = [ALL_PASSES, *pass_ids]
selected_pass = st.sidebar.selectbox(
    "Pass (urut per ground station)", pass_options, index=1 if pass_ids else 0
)
minimum_points = st.sidebar.number_input(
    "Sampel minimum per pass",
    min_value=3,
    max_value=500,
    value=5,
    help="Pass dengan pasangan data kurang dari nilai ini tidak dimasukkan ke ringkasan korelasi.",
)

telemetry_types = sorted(data["telemetry_type"].dropna().astype(str).unique())
selected_types = st.sidebar.multiselect(
    "Jenis telemetry",
    telemetry_types,
    default=telemetry_types,
)

analysis_scope = station_scope.copy()
if selected_pass != ALL_PASSES:
    analysis_scope = analysis_scope[analysis_scope["pass_id"].astype(str) == selected_pass]

valid_times = analysis_scope["timestamp_log"].dropna()
if not valid_times.empty:
    first_date = valid_times.min().date()
    last_date = valid_times.max().date()
    date_range = st.sidebar.date_input(
        "Rentang tanggal",
        value=(first_date, last_date),
        min_value=first_date,
        max_value=last_date,
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
        analysis_scope = analysis_scope[
            analysis_scope["timestamp_log"].dt.date.between(start_date, end_date)
        ]

filtered = analysis_scope[
    analysis_scope["telemetry_type"].astype(str).isin(selected_types)
].copy()

numeric_columns = [
    column
    for column in filtered.select_dtypes(include="number").columns
    if filtered[column].notna().any()
]

col1, col2, col3 = st.columns(3)
col1.metric("Baris tersaring", f"{len(filtered):,}")
col2.metric("Pass tersedia", f"{filtered['pass_id'].nunique():,}")
col3.metric("Jenis telemetry", f"{filtered['telemetry_type'].nunique():,}")

with st.expander("Panduan interpretasi", expanded=True):
    st.write(
        "Daya Panel 1–3 mengikuti pemetaan yang kamu konfirmasi: indeks 0–2. "
        "Sumbu CSS ditampilkan sebagai sumbu bodi X/Y/Z; arah geografisnya tidak "
        "diasumsikan. Grafik eksplorasi umum tidak menyelaraskan waktu antarjenis "
        "telemetry; tab CSS–Koordinat mencocokkan waktu PCU dan VAS/STS dengan "
        "toleransi yang dapat diatur. "
        "Korelasi yang ditampilkan bersifat deskriptif, bukan bukti sebab-akibat; "
        "baris duplikat tidak dihapus otomatis."
    )

if filtered.empty:
    st.warning(
        "Tidak ada baris yang cocok dengan filter jenis telemetry; "
        "analisis khusus tetap memakai PCU/VAS-STS sesuai kebutuhan."
    )

st.subheader("Tren terhadap waktu")
available_time_metrics = [
    column for column in numeric_columns if filtered[column].notna().any()
]
if selected_pass == ALL_PASSES:
    st.info("Pilih satu pass di panel kiri untuk melihat tren waktunya.")
elif not available_time_metrics:
    st.info("Tidak ada kolom numerik terisi untuk tren pada filter ini.")
else:
    metric = st.selectbox(
        "Variabel",
        available_time_metrics,
        format_func=lambda column: DISPLAY_NAMES.get(column, column),
    )
    trend = filtered.dropna(subset=["timestamp_log", metric]).sort_values("timestamp_log")
    if trend.empty:
        st.info("Tidak ada nilai dan timestamp yang valid untuk variabel ini.")
    else:
        figure = px.line(
            trend,
            x="timestamp_log",
            y=metric,
            color="telemetry_type",
            markers=True,
            labels={
                "timestamp_log": "Waktu log",
                metric: DISPLAY_NAMES.get(metric, metric),
                "telemetry_type": "Jenis telemetry",
            },
        )
        st.plotly_chart(figure, width="stretch")

st.subheader("Hubungan dua variabel")
if len(numeric_columns) >= 2:
    x_column, y_column = st.columns(2)
    x_metric = x_column.selectbox(
        "Variabel X",
        numeric_columns,
        index=0,
        format_func=lambda column: DISPLAY_NAMES.get(column, column),
        key="scatter_x",
    )
    y_metric = y_column.selectbox(
        "Variabel Y",
        numeric_columns,
        index=1,
        format_func=lambda column: DISPLAY_NAMES.get(column, column),
        key="scatter_y",
    )
    paired = filtered.dropna(subset=[x_metric, y_metric])
    if paired.empty:
        st.info(
            "Tidak ada baris yang berisi kedua variabel ini sekaligus. "
            "Pilih pasangan variabel yang tercatat bersama dalam jenis telemetry yang sama."
        )
    else:
        figure = px.scatter(
            paired,
            x=x_metric,
            y=y_metric,
            color="telemetry_type",
            hover_data=["timestamp_log", "pass_id"],
            labels={
                x_metric: DISPLAY_NAMES.get(x_metric, x_metric),
                y_metric: DISPLAY_NAMES.get(y_metric, y_metric),
                "telemetry_type": "Jenis telemetry",
            },
        )
        st.plotly_chart(figure, width="stretch")
        if x_metric == y_metric:
            st.info("Pilih dua variabel yang berbeda untuk menghitung korelasi.")
        else:
            correlation_rows = []
            for telemetry_type, group in paired.groupby("telemetry_type"):
                if len(group) < 2:
                    continue
                correlation = group[x_metric].corr(group[y_metric])
                if pd.notna(correlation):
                    correlation_rows.append(
                        {
                            "Jenis telemetry": telemetry_type,
                            "Jumlah pasangan": len(group),
                            "Korelasi Pearson": correlation,
                        }
                    )
            if correlation_rows:
                st.caption("Korelasi dihitung terpisah untuk tiap jenis telemetry.")
                st.dataframe(pd.DataFrame(correlation_rows), hide_index=True)
else:
    st.info("Belum cukup kolom numerik terisi untuk membandingkan dua variabel.")

css_temperature_tab, battery_tab, coordinate_tab, method_tab = st.tabs(
    ["CSS–Temperatur", "CSS–Daya/Baterai", "CSS–Koordinat", "Rumus & batasan"]
)

pcu_analysis = analysis_scope[
    analysis_scope["telemetry_type"].astype(str) == "PCU"
].drop_duplicates().copy()
ltt_analysis = analysis_scope[
    analysis_scope["telemetry_type"].astype(str) == "LTT"
].drop_duplicates().copy()
css_temperature_analysis = combine_ltt_and_pcu(ltt_analysis, pcu_analysis)

with css_temperature_tab:
    st.subheader("Hubungan Coarse Sun Sensor dan temperatur tiap sisi")
    available_css = [
        column
        for column in CSS_COLUMNS
        if column in css_temperature_analysis
        and css_temperature_analysis[column].notna().any()
    ]
    available_temperature = [
        column
        for column in TEMPERATURE_COLUMNS
        if column in css_temperature_analysis
        and css_temperature_analysis[column].notna().any()
    ]
    if css_temperature_analysis.empty or not available_css or not available_temperature:
        st.info("Data CSS dan temperatur tidak tersedia dalam filter ini.")
    else:
        css_column = st.selectbox(
            "Kanal CSS",
            available_css,
            format_func=lambda column: DISPLAY_NAMES.get(column, column),
            key="temperature_css",
        )
        temperature_column = st.selectbox(
            "Sensor temperatur",
            available_temperature,
            format_func=lambda column: DISPLAY_NAMES.get(column, column),
            key="temperature_sensor",
        )
        if selected_pass == ALL_PASSES:
            pass_results = correlations_by_pass(
                css_temperature_analysis,
                css_column,
                temperature_column,
                int(minimum_points),
            )
            if pass_results.empty:
                st.info(
                    "Belum ada pass dengan cukup pasangan data untuk menghitung korelasi."
                )
            else:
                median_rho = pass_results["Spearman rho"].median()
                st.metric("Median Spearman antar-pass", f"{median_rho:.3f}")
                st.caption(
                    f"{len(pass_results)} pass memenuhi batas minimal "
                    f"{int(minimum_points)} pasangan. Nilai ini merangkum korelasi "
                    "di dalam tiap pass, bukan korelasi gabungan semua pass."
                )
                st.dataframe(pass_results, hide_index=True, width="stretch")
        else:
            stats = pairwise_stats(
                css_temperature_analysis, css_column, temperature_column
            )
            metric_columns = st.columns(3)
            metric_columns[0].metric("Pasangan data", f"{stats['n']:,}")
            metric_columns[1].metric(
                "Pearson r",
                "—" if stats["pearson"] is None else f"{stats['pearson']:.3f}",
            )
            metric_columns[2].metric(
                "Spearman rho",
                "—" if stats["spearman"] is None else f"{stats['spearman']:.3f}",
            )
            paired = css_temperature_analysis.dropna(
                subset=[css_column, temperature_column]
            )
            if not paired.empty:
                figure = px.scatter(
                    paired,
                    x=css_column,
                    y=temperature_column,
                    hover_data=["timestamp_log"],
                    labels={
                        css_column: DISPLAY_NAMES.get(css_column, css_column),
                        temperature_column: DISPLAY_NAMES.get(
                            temperature_column, temperature_column
                        ),
                    },
                )
                st.plotly_chart(figure, width="stretch")
        st.caption(
            "Sumber data: LTT bila tersedia untuk pass tersebut; PCU menjadi "
            "cadangan untuk pass tanpa LTT. "
            "Sensor CSS mengukur respons terhadap cahaya, bukan daya panel secara "
            "langsung. Temperatur dapat merespons paparan dengan jeda; korelasi "
            "serentak ini tidak membuktikan sebab-akibat."
        )

with battery_tab:
    st.subheader("Hubungan CSS, daya solar, dan baterai")
    battery_css_source = combine_ltt_and_pcu(ltt_analysis, pcu_analysis)
    available_css = [
        column
        for column in CSS_COLUMNS
        if column in battery_css_source
        and battery_css_source[column].notna().any()
    ]
    available_measurements = [
        measurement
        for measurement in ("ma", "v")
        if any(
            power_column in pcu_analysis
            and pcu_analysis[power_column].notna().any()
            and battery_column in pcu_analysis
            and pcu_analysis[battery_column].notna().any()
            for _, power_column, current_column, voltage_column in PANEL_BATTERY_PAIRS
            for battery_column in (
                current_column if measurement == "ma" else voltage_column,
            )
        )
    ]
    if pcu_analysis.empty or not available_css or not available_measurements:
        st.info("Data CSS, daya panel, atau baterai PCU tidak tersedia.")
    else:
        controls = st.columns(3)
        with controls[0]:
            css_column = st.selectbox(
                "Kanal CSS",
                available_css,
                format_func=lambda column: DISPLAY_NAMES.get(column, column),
                key="battery_css",
            )
        with controls[1]:
            battery_measurement = st.selectbox(
                "Nilai baterai",
                available_measurements,
                format_func=lambda measurement: (
                    "Arus baterai [mA]"
                    if measurement == "ma"
                    else "Tegangan baterai [V]"
                ),
                key="battery_variable",
            )
        available_pairs = []
        for number, power_column, current_column, voltage_column in PANEL_BATTERY_PAIRS:
            battery_column = (
                current_column if battery_measurement == "ma" else voltage_column
            )
            if (
                power_column in pcu_analysis
                and pcu_analysis[power_column].notna().any()
                and battery_column in pcu_analysis
                and pcu_analysis[battery_column].notna().any()
            ):
                available_pairs.append((number, power_column, battery_column))
        with controls[2]:
            panel_number = st.selectbox(
                "Pasangan panel–baterai",
                [number for number, _, _ in available_pairs],
                format_func=lambda number: f"Panel {number} ↔ Baterai {number}",
                key="panel_battery_pair",
            )
        _, power_column, battery_column = next(
            pair for pair in available_pairs if pair[0] == panel_number
        )
        match_tolerance = st.slider(
            "Toleransi pencocokan LTT–log",
            min_value=0,
            max_value=10,
            value=2,
            help="Nilai CSS dari LTT dipasangkan ke daya/baterai dari log pada pass yang sama.",
        )
        css_match_columns = ["pass_id", "timestamp_log", css_column]
        if "pcu_system_time" in battery_css_source.columns:
            css_match_columns.append("pcu_system_time")
        css_match = battery_css_source[css_match_columns].dropna(
            subset=["pass_id", "timestamp_log"]
        ).copy()
        css_match["ltt_time"] = matching_timestamp(css_match)
        pcu_match = pcu_analysis.copy()
        pcu_match["pcu_time"] = matching_timestamp(pcu_match)
        pcu_match = pcu_match.dropna(subset=["pass_id", "pcu_time"])[
            ["pass_id", "pcu_time", power_column, battery_column]
        ]
        pcu_match = pcu_match.drop_duplicates(
            ["pass_id", "pcu_time"], keep="last"
        )
        css_match = css_match.drop_duplicates(
            ["pass_id", "ltt_time"], keep="last"
        )
        joined = pd.merge_asof(
            css_match.sort_values("ltt_time"),
            pcu_match.sort_values("pcu_time"),
            left_on="ltt_time",
            right_on="pcu_time",
            by="pass_id",
            direction="nearest",
            tolerance=pd.Timedelta(minutes=match_tolerance),
        )
        valid_power_matches = joined.dropna(subset=[css_column, power_column])
        valid_battery_matches = joined.dropna(
            subset=[power_column, battery_column]
        )
        st.info(
            f"Pemetaan mentor: Panel {panel_number} (indeks {panel_number - 1}) "
            f"↔ Baterai {panel_number}. Tahap pertama membandingkan "
            f"{DISPLAY_NAMES.get(css_column, css_column)} dengan daya panel; "
            f"tahap kedua membandingkan daya itu dengan baterainya. "
            "CSS diambil dari LTT bila tersedia; pass lain memakai data PCU. "
            f"{len(valid_power_matches):,} sampel CSS berhasil dicocokkan dengan log "
            f"dalam toleransi {match_tolerance} menit."
        )
        if selected_pass == ALL_PASSES:
            summary_rows = []
            detail_rows = []
            for stage, joined_frame, x_column, y_column, stage_name in (
                (
                    "CSS → daya panel",
                    joined,
                    css_column,
                    power_column,
                    "CSS–Daya",
                ),
                (
                    "Daya panel → baterai",
                    pcu_match,
                    power_column,
                    battery_column,
                    "Daya–Baterai",
                ),
            ):
                result = correlations_by_pass(
                    joined_frame, x_column, y_column, int(minimum_points)
                )
                summary_rows.append(
                    {
                        "Tahap": stage,
                        "Pass memenuhi batas sampel": len(result),
                        "Median Spearman rho": (
                            result["Spearman rho"].median()
                            if not result.empty
                            else None
                        ),
                    }
                )
                if not result.empty:
                    detail = result.copy()
                    detail.insert(1, "Tahap", stage_name)
                    detail_rows.append(detail)
            st.dataframe(
                pd.DataFrame(summary_rows), hide_index=True, width="stretch"
            )
            if detail_rows:
                with st.expander("Rincian korelasi setiap pass"):
                    st.dataframe(
                        pd.concat(detail_rows, ignore_index=True),
                        hide_index=True,
                        width="stretch",
                    )
            else:
                st.info(
                    "Belum ada pass dengan cukup pasangan data untuk menghitung korelasi."
                )
        else:
            stage_rows = []
            for stage, frame, x_column, y_column in (
                ("CSS → daya panel", joined, css_column, power_column),
                (
                    "Daya panel → baterai",
                    pcu_match,
                    power_column,
                    battery_column,
                ),
            ):
                stats = pairwise_stats(frame, x_column, y_column)
                stage_rows.append(
                    {
                        "Tahap": stage,
                        "Pasangan data": stats["n"],
                        "Pearson r": stats["pearson"],
                        "Spearman rho": stats["spearman"],
                    }
                )
            st.dataframe(pd.DataFrame(stage_rows), hide_index=True, width="stretch")
            stage_charts = st.columns(2)
            with stage_charts[0]:
                css_power_pairs = joined.dropna(
                    subset=[css_column, power_column]
                )
                if not css_power_pairs.empty:
                    st.plotly_chart(
                        px.scatter(
                            css_power_pairs,
                            x=css_column,
                            y=power_column,
                            hover_data=["timestamp_log"],
                            labels={
                                css_column: DISPLAY_NAMES.get(css_column, css_column),
                                power_column: DISPLAY_NAMES.get(
                                    power_column, power_column
                                ),
                            },
                        ),
                        width="stretch",
                    )
            with stage_charts[1]:
                power_battery_pairs = pcu_match.dropna(
                    subset=[power_column, battery_column]
                )
                if not power_battery_pairs.empty:
                    st.plotly_chart(
                        px.scatter(
                            power_battery_pairs,
                            x=power_column,
                            y=battery_column,
                            hover_data=["pcu_time"],
                            labels={
                                power_column: DISPLAY_NAMES.get(
                                    power_column, power_column
                                ),
                                battery_column: DISPLAY_NAMES.get(
                                    battery_column, battery_column
                                ),
                            },
                        ),
                        width="stretch",
                    )
        st.caption(
            "Pemetaan fisik CSS ke plat tertentu tidak diasumsikan. Nilai arus dan "
            "tegangan baterai adalah pembacaan saat itu, bukan langsung jumlah muatan "
            "tersimpan. Korelasi tidak membuktikan sebab-akibat."
        )

with coordinate_tab:
    st.subheader("Penyelarasan CSS dengan RA/Dec/Az VAS-STS")
    vas_analysis = analysis_scope[
        analysis_scope["telemetry_type"].astype(str) == "VAS_STS"
    ].copy()
    coordinate_sources = []
    for name, prefix in COORDINATE_GROUPS.items():
        if any(
            f"{prefix}_{axis}" in ltt_analysis
            and ltt_analysis[f"{prefix}_{axis}"].notna().any()
            for axis in ("ra", "de", "az")
        ):
            coordinate_sources.append((f"{name} (LTT)", prefix, "LTT"))
        if any(
            f"{prefix}_{axis}" in vas_analysis
            and vas_analysis[f"{prefix}_{axis}"].notna().any()
            for axis in ("ra", "de", "az")
        ):
            coordinate_sources.append((f"{name} (VAS/STS)", prefix, "VAS_STS"))
    coordinate_css_source = combine_ltt_and_pcu(ltt_analysis, pcu_analysis)
    coordinate_css_columns = [
        column
        for column in CSS_COLUMNS
        if column in coordinate_css_source
        and coordinate_css_source[column].notna().any()
    ]
    if (
        not coordinate_sources
        or not coordinate_css_columns
    ):
        st.info("Data CSS dan koordinat LTT/VAS-STS tidak tersedia dalam filter ini.")
    else:
        control_columns = st.columns(3)
        with control_columns[0]:
            coordinate_source_name = st.selectbox(
                "Sumber koordinat",
                [name for name, _, _ in coordinate_sources],
                key="coordinate_group",
            )
        coordinate_specs = {
            name: (prefix, source_kind)
            for name, prefix, source_kind in coordinate_sources
        }
        coordinate_prefix, coordinate_kind = coordinate_specs[coordinate_source_name]
        coordinate_frame = (
            ltt_analysis if coordinate_kind == "LTT" else vas_analysis
        )
        available_axes = [
            axis
            for axis in ("ra", "de", "az")
            if f"{coordinate_prefix}_{axis}" in coordinate_frame.columns
            and coordinate_frame[f"{coordinate_prefix}_{axis}"].notna().any()
        ]
        with control_columns[1]:
            coordinate_axis = st.selectbox(
                "Komponen",
                available_axes,
                format_func=lambda axis: {"ra": "RA", "de": "Dec", "az": "Az"}[axis],
                key="coordinate_axis",
            )
        coordinate_column = f"{coordinate_prefix}_{coordinate_axis}"
        with control_columns[2]:
            coordinate_css = st.selectbox(
                "Kanal CSS",
                coordinate_css_columns,
                format_func=lambda column: DISPLAY_NAMES.get(column, column),
                key="coordinate_css",
            )

        tolerance_minutes = st.slider(
            "Toleransi selisih waktu pencocokan (menit)",
            min_value=0,
            max_value=10,
            value=2,
            help="CSS dan koordinat dicocokkan berdasarkan pass dan waktu terdekat.",
        )
        duplicate_policy = st.radio(
            "Timestamp koordinat berulang",
            [
                "Gunakan hanya timestamp unik (disarankan)",
                "Gunakan baris terakhir pada waktu yang sama",
            ],
            horizontal=True,
        )

        css_match_columns = ["pass_id", "timestamp_log", coordinate_css]
        if "pcu_system_time" in coordinate_css_source.columns:
            css_match_columns.append("pcu_system_time")
        css_match = coordinate_css_source[css_match_columns].copy()
        css_match["css_time"] = matching_timestamp(css_match)
        css_match = css_match.dropna(subset=["pass_id", "css_time"])
        duplicate_css_rows = css_match.duplicated(
            ["pass_id", "css_time"], keep=False
        )
        duplicate_css_count = int(duplicate_css_rows.sum())
        css_match = css_match.drop_duplicates(
            ["pass_id", "css_time"], keep="last"
        )

        coordinate_match = coordinate_frame[
            ["pass_id", "timestamp_log", coordinate_column]
        ].copy()
        coordinate_match["coordinate_time"] = pd.to_datetime(
            coordinate_match["timestamp_log"]
        ).astype("datetime64[ns]")
        coordinate_match = coordinate_match.dropna(
            subset=["pass_id", "coordinate_time"]
        )
        duplicate_coordinate_rows = coordinate_match.duplicated(
            ["pass_id", "coordinate_time"], keep=False
        )
        duplicate_coordinate_count = int(duplicate_coordinate_rows.sum())
        if duplicate_policy == "Gunakan hanya timestamp unik (disarankan)":
            coordinate_match = coordinate_match[~duplicate_coordinate_rows]
        else:
            coordinate_match = coordinate_match.drop_duplicates(
                ["pass_id", "coordinate_time"], keep="last"
            )
        coordinate_match = coordinate_match[
            ["pass_id", "coordinate_time", coordinate_column]
        ]

        css_match = css_match[["pass_id", "css_time", coordinate_css]].sort_values(
            "css_time"
        )
        coordinate_match = coordinate_match.sort_values("coordinate_time")
        matched = pd.merge_asof(
            css_match,
            coordinate_match,
            left_on="css_time",
            right_on="coordinate_time",
            by="pass_id",
            direction="nearest",
            tolerance=pd.Timedelta(minutes=tolerance_minutes),
        )
        matched["selisih_waktu_menit"] = (
            matched["css_time"] - matched["coordinate_time"]
        ).dt.total_seconds() / 60
        matched_pairs = matched.dropna(
            subset=[coordinate_css, coordinate_column]
        ).copy()
        if duplicate_coordinate_count:
            st.caption(
                f"{duplicate_coordinate_count:,} baris koordinat memiliki timestamp "
                "berulang; kebijakan di atas menentukan cara penanganannya."
            )
        if duplicate_css_count:
            st.caption(
                f"{duplicate_css_count:,} baris CSS memiliki timestamp berulang; "
                "pencocokan memakai satu baris terakhir per pass dan waktu."
            )

        if selected_pass == ALL_PASSES:
            if matched_pairs.empty:
                st.info("Tidak ada pasangan CSS-koordinat dalam toleransi waktu ini.")
            else:
                coverage = (
                    matched.groupby("pass_id")
                    .agg(
                        **{
                            "Sampel CSS": ("css_time", "size"),
                            "Sampel cocok berisi nilai": (
                                coordinate_column,
                                "count",
                            ),
                        }
                    )
                    .reset_index()
                )
                st.metric("Pasangan valid", f"{len(matched_pairs):,}")
                st.dataframe(coverage, hide_index=True, width="stretch")
                st.info(
                    "Pilih satu pass pada panel kiri untuk melihat grafik terhadap "
                    "waktu dan scatter koordinat-CSS."
                )
        else:
            st.metric(
                "Pasangan valid",
                f"{len(matched_pairs):,} / {len(css_match):,} sampel CSS",
            )
            if not matched_pairs.empty:
                axis_label = {"ra": "RA", "de": "Dec", "az": "Az"}[
                    coordinate_axis
                ]
                st.caption(
                    f"Offset median waktu CSS terhadap koordinat: "
                    f"{matched_pairs['selisih_waktu_menit'].median():.2f} menit. "
                    f"Kolom ditampilkan sebagai {coordinate_source_name} {axis_label}; "
                    "satuan dan kerangka koordinat belum dikonfirmasi."
                )
                scatter = px.scatter(
                    matched_pairs,
                    x=coordinate_column,
                    y=coordinate_css,
                    hover_data=[
                        "css_time",
                        "coordinate_time",
                        "selisih_waktu_menit",
                    ],
                    labels={
                        coordinate_column: DISPLAY_NAMES.get(
                            coordinate_column, coordinate_column
                        ),
                        coordinate_css: DISPLAY_NAMES.get(
                            coordinate_css, coordinate_css
                        ),
                    },
                )
                st.plotly_chart(scatter, width="stretch")
                time_column, coordinate_time_column = st.columns(2)
                with time_column:
                    st.plotly_chart(
                        px.line(
                            matched_pairs.sort_values("css_time"),
                            x="css_time",
                            y=coordinate_css,
                            markers=True,
                            labels={
                                "css_time": "Waktu CSS",
                                coordinate_css: DISPLAY_NAMES.get(
                                    coordinate_css, coordinate_css
                                ),
                            },
                        ),
                        width="stretch",
                    )
                with coordinate_time_column:
                    st.plotly_chart(
                        px.line(
                            matched_pairs.sort_values("css_time"),
                            x="css_time",
                            y=coordinate_column,
                            markers=True,
                            labels={
                                "css_time": "Waktu CSS",
                                coordinate_column: DISPLAY_NAMES.get(
                                    coordinate_column, coordinate_column
                                ),
                            },
                        ),
                        width="stretch",
                    )
        st.warning(
            "RA/Az adalah sudut melingkar; grafik ini hanya eksplorasi visual. "
            "Jangan tafsirkan korelasi linear mentah dekat batas sudut, dan verifikasi "
            "arti serta satuan tiap grup RA/Dec/Az sebelum menyimpulkan hubungan."
        )

with method_tab:
    st.subheader("Rumus analisis yang digunakan")
    st.markdown(
        "**Asosiasi CSS–temperatur** dihitung dari pasangan waktu pada satu pass "
        "menggunakan Pearson (linear) dan Spearman (monotonik)."
    )
    st.latex(
        r"r_{XY}=\frac{\sum_t(X_t-\bar X)(Y_t-\bar Y)}"
        r"{\sqrt{\sum_t(X_t-\bar X)^2\sum_t(Y_t-\bar Y)^2}}"
    )
    st.markdown("**Daya kanal panel** dihitung dari tegangan V dan arus mA:")
    st.latex(r"P_i(t)=\frac{U_i(t)\,I_i(t)}{1000}\quad[\mathrm{W}]")
    st.markdown(
        "**Model pasangan panel–baterai:** sesuai pemetaan mentor, kanal daya "
        "kelompok ke-j dibandingkan dengan pembacaan baterai ke-j, sambil "
        "mempertimbangkan temperatur dan pass."
    )
    st.latex(
        r"B_j(t)=\beta_{0j}+\beta_jP_j(t)"
        r"+\sum_s\gamma_{sj}T_s(t)+\delta_j\,\mathrm{pass}(t)+\epsilon_j(t)"
    )
    st.markdown(
        "**Muatan terakumulasi (perkiraan):** perlu mengintegrasikan arus baterai "
        "dari waktu ke waktu. Rumus ini hanya bermakna jika kolom arus benar-benar "
        "arus pengisian, arah tandanya diketahui, dan interval waktunya valid."
    )
    st.latex(
        r"Q_{j,\mathrm{Ah}}(t_n)="
        r"\frac{1}{3.6\times10^6}\sum_{k=1}^{n}"
        r"I_{j,\mathrm{mA}}(t_k)\,\Delta t_k\quad[\Delta t_k\text{ dalam detik}]"
    )
    st.markdown(
        "**Lag termal:** temperatur mungkin merespons paparan cahaya setelah jeda; "
        "hubungan CSS–temperatur dengan jeda waktu dapat diuji setelah interval "
        "sampling dipastikan."
    )
    st.latex(r"T_s(t+\tau)=\alpha_s+\beta_{ks}C_k(t)+\epsilon_s(t)")
    st.markdown(
        "**Sudut RA/Az:** setelah satuan derajat dikonfirmasi, representasikan sudut "
        "melingkar dengan sinus dan kosinus agar 0° dan 360° tidak dianggap berjauhan."
    )
    st.latex(
        r"x_\theta=\cos\!\left(\theta\frac{\pi}{180}\right),\qquad"
        r"y_\theta=\sin\!\left(\theta\frac{\pi}{180}\right)"
    )
    st.info(
        "Korelasi menunjukkan asosiasi, bukan sebab-akibat. CSS dibandingkan dengan "
        "koordinat setelah pencocokan waktu; CSS tidak dipetakan ke plat fisik tertentu. "
        "Pasangan panel-baterai mengikuti keterangan mentor. Arus/tegangan bukan "
        "langsung ukuran energi atau kapasitas baterai yang tersimpan."
    )

st.subheader("Data tersaring")
st.dataframe(filtered, width="stretch", hide_index=True)
st.download_button(
    "Unduh CSV hasil filter",
    data=filtered.to_csv(index=False).encode("utf-8"),
    file_name="telemetri_lapan_a2_tersaring.csv",
    mime="text/csv",
)

st.markdown("---")
st.subheader("Analisis perubahan telemetri mingguan")
st.caption(
    "Analisis mengikuti pilihan ground station dan jenis telemetry di sidebar, "
    "mencakup semua pass serta seluruh rentang tanggal yang tersedia. "
    "Pilih satu jenis telemetry dan parameter agar sumber pengukuran tidak tercampur. "
    "Minggu dihitung Senin–Minggu; untuk PCU, System Time digunakan jika tersedia."
)

weekly_scope = station_scope[
    station_scope["telemetry_type"].astype(str).isin(selected_types)
].copy()
weekly_type_options = []
weekly_metrics_by_type = {}
for telemetry_type, telemetry_frame in weekly_scope.groupby("telemetry_type"):
    available_metrics = [
        column
        for column in telemetry_frame.select_dtypes(include="number").columns
        if telemetry_frame[column].notna().any()
        and column not in {"gps_week", "gps_sow_s", "gps_utc_s", "sts_seq_num"}
    ]
    if available_metrics:
        weekly_type_options.append(str(telemetry_type))
        weekly_metrics_by_type[str(telemetry_type)] = available_metrics

if not weekly_type_options:
    st.info("Tidak ada parameter numerik untuk analisis mingguan pada filter ini.")
else:
    preferred_type_index = (
        weekly_type_options.index("PCU") if "PCU" in weekly_type_options else 0
    )
    weekly_type = st.selectbox(
        "Jenis telemetry untuk analisis mingguan",
        weekly_type_options,
        index=preferred_type_index,
        key="weekly_telemetry_type",
    )
    type_metrics = weekly_metrics_by_type[weekly_type]
    preferred_metric = next(
        (
            candidate
            for candidate in ("p_sol_total_w", "batt_1_ma", "css_x_plus_ma")
            if candidate in type_metrics
        ),
        type_metrics[0],
    )
    selected_weekly_metric = st.selectbox(
        "Parameter yang dianalisis",
        type_metrics,
        index=type_metrics.index(preferred_metric),
        format_func=lambda column: DISPLAY_NAMES.get(column, column),
        key="weekly_telemetry_metric",
    )

    weekly_input = weekly_scope[
        weekly_scope["telemetry_type"].astype(str) == weekly_type
    ].copy()
    weekly_input["report_time"] = matching_timestamp(weekly_input)
    weekly_summary, excluded_weekly_timestamps = build_weekly_summary(
        weekly_input,
        selected_weekly_metric,
    )
    if excluded_weekly_timestamps:
        st.warning(
            f"{excluded_weekly_timestamps:,} baris dikecualikan karena timestamp "
            "telemetrinya berbeda lebih dari 7 hari dari waktu awal pass. "
            "Ini mencegah timestamp anomali menggeser analisis ke minggu yang salah."
        )

    observed_weekly = weekly_summary[weekly_summary["sample_count"] > 0].copy()
    if observed_weekly.empty:
        st.info("Belum ada nilai dan timestamp valid untuk parameter ini.")
    else:
        weekly_range_options = {
            "8 minggu terakhir": 8,
            "12 minggu terakhir": 12,
            "26 minggu terakhir": 26,
            "52 minggu terakhir": 52,
            "Seluruh periode": None,
        }
        selected_week_range = st.selectbox(
            "Rentang minggu yang ditampilkan",
            list(weekly_range_options),
            index=1,
            key="weekly_display_range",
        )
        weeks_to_show = weekly_range_options[selected_week_range]
        visible_weekly = (
            weekly_summary.tail(weeks_to_show)
            if weeks_to_show is not None
            else weekly_summary
        )
        visible_observed = visible_weekly[
            visible_weekly["sample_count"] > 0
        ].copy()

        latest_week = observed_weekly.iloc[-1]
        summary_columns = st.columns(3)
        summary_columns[0].metric(
            "Median minggu terbaru",
            f"{latest_week['median_value']:,.4g}",
            border=True,
        )
        summary_columns[1].metric(
            "Sampel minggu terbaru",
            f"{int(latest_week['sample_count']):,}",
            border=True,
        )
        if (
            latest_week["previous_week_samples"] > 0
            and pd.notna(latest_week["median_change"])
        ):
            change_text = f"{latest_week['median_change']:+,.4g}"
            if pd.notna(latest_week["median_change_percent"]):
                change_text += f" ({latest_week['median_change_percent']:+.2f}%)"
            else:
                change_text += " (persentase tidak dihitung karena median minggu sebelumnya 0)"
        else:
            change_text = "Tidak ada data minggu sebelumnya"
        summary_columns[2].metric(
            "Perubahan vs minggu kalender sebelumnya",
            change_text,
            border=True,
        )

        weekly_chart_data = visible_weekly[
            ["week_start", "median_value"]
        ].rename(
            columns={
                "week_start": "Awal minggu",
                "median_value": "Median mingguan",
            }
        )
        median_figure = px.line(
            weekly_chart_data,
            x="Awal minggu",
            y="Median mingguan",
            markers=True,
            title=f"Median mingguan — {DISPLAY_NAMES.get(selected_weekly_metric, selected_weekly_metric)}",
        )
        st.plotly_chart(
            median_figure,
            width="stretch",
            alt=f"Median mingguan {DISPLAY_NAMES.get(selected_weekly_metric, selected_weekly_metric)}",
        )

        weekly_changes = visible_observed.dropna(
            subset=["median_change_percent"]
        ).copy()
        if not weekly_changes.empty:
            change_figure = px.bar(
                weekly_changes,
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

st.markdown("---")
st.caption("© 2026 Created by weirDemigod")
