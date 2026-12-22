from pathlib import Path
import re
import pandas as pd

BLOCK_HEADER_RE = re.compile(
    r"^(?P<ts>\d{4}/\d{2}/\d{2}\s+\d{2}:\d{2}:\d{2})\s+(?P<title>.+?)\s*$"
)
RA_DE_AZ_RE = re.compile(
    r"\(\s*(?P<ra>-?\d+(?:\.\d+)?)\s*,\s*(?P<de>-?\d+(?:\.\d+)?)\s*,\s*(?P<az>-?\d+(?:\.\d+)?)\s*\)"
)
NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
PASS_NAME_RE = re.compile(
    r"^(?P<dt>\d{8}_\d{6})(?P<source>log|ltt)_(?P<station>[A-Za-z0-9_-]+)\.txt$",
    re.IGNORECASE,
)
LTT_STANDARD_COLUMNS = {
    "T_X+": "temp_x_plus_c",
    "T_X-": "temp_x_minus_c",
    "T_Y+": "temp_y_plus_c",
    "T_Y-": "temp_y_minus_c",
    "T_Z+": "temp_z_plus_c",
    "T_Z-": "temp_z_minus_c",
    "T_Mid": "temp_mid_c",
    "CSS_XP": "css_x_plus_ma",
    "CSS_XM": "css_x_minus_ma",
    "CSS_YP": "css_y_plus_ma",
    "CSS_YM": "css_y_minus_ma",
    "CSS_ZP": "css_z_plus_ma",
    "CSS_ZM": "css_z_minus_ma",
}
LTT_COORDINATE_COLUMNS = {
    "RA_XM": "ltt_xm_ra",
    "DE_XM": "ltt_xm_de",
    "AZ_XM": "ltt_xm_az",
    "RA_YM": "ltt_ym_ra",
    "DE_YM": "ltt_ym_de",
    "AZ_YM": "ltt_ym_az",
    "RA_ZM": "ltt_zm_ra",
    "DE_ZM": "ltt_zm_de",
    "AZ_ZM": "ltt_zm_az",
    "RANAngMom": "ltt_n_angmom_ra",
    "DENAngMom": "ltt_n_angmom_de",
    "AZNAngMom": "ltt_n_angmom_az",
}
PASS_TIMESTAMP_TOLERANCE = pd.Timedelta(days=7)


def extract_float(pattern: str, text: str) -> float | None:
    m = re.search(pattern, text, flags=re.MULTILINE)
    if not m:
        return None
    num_m = NUM_RE.search(m.group(1))
    return float(num_m.group(0)) if num_m else None


def extract_str(pattern: str, text: str) -> str | None:
    m = re.search(pattern, text, flags=re.MULTILINE)
    return m.group(1).strip() if m else None


def parse_pass_meta(filename: str) -> dict:
    m = PASS_NAME_RE.match(filename)
    if m:
        dt_raw = m.group("dt")
        pass_dt = f"{dt_raw[:4]}-{dt_raw[4:6]}-{dt_raw[6:8]} {dt_raw[9:11]}:{dt_raw[11:13]}:{dt_raw[13:15]}"
        station = m.group("station")
        return {
            "pass_id": f"{dt_raw}_{station}",
            "pass_start_time": pass_dt,
            "ground_station": station,
            "source_kind": m.group("source").lower(),
        }
    return {
        "pass_id": filename.removesuffix(".txt"),
        "pass_start_time": None,
        "ground_station": None,
        "source_kind": None,
    }


def parse_ltt_rows(text: str) -> list[dict]:
    rows = []
    header = None
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells and cells[0] == "Time" and "CSS_XP" in cells:
            header = cells
            continue
        if header is None or len(cells) != len(header):
            continue
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", cells[0]):
            continue

        values = dict(zip(header, cells))
        timestamp = values.pop("Time")
        parsed = {
            "telemetry_type": "LTT",
            "timestamp_log": timestamp,
        }
        for column, value in values.items():
            number_match = NUM_RE.search(value)
            numeric_value = float(number_match.group(0)) if number_match else None
            raw_column = re.sub(r"[^A-Za-z0-9]+", "_", column).strip("_").lower()
            parsed[f"ltt_{raw_column}"] = numeric_value
            standard_column = LTT_STANDARD_COLUMNS.get(column)
            if standard_column:
                parsed[standard_column] = numeric_value
            coordinate_column = LTT_COORDINATE_COLUMNS.get(column)
            if coordinate_column:
                parsed[coordinate_column] = numeric_value
        rows.append(parsed)
    return rows


def iter_blocks(text: str):
    lines = text.splitlines()
    current_ts = None
    current_title = None
    buf = []

    for line in lines:
        m = BLOCK_HEADER_RE.match(line)
        if m:
            if current_ts is not None:
                yield current_ts, current_title, "\n".join(buf)
            current_ts = m.group("ts")
            current_title = m.group("title")
            buf = []
        elif current_ts is not None:
            buf.append(line)

    if current_ts is not None:
        yield current_ts, current_title, "\n".join(buf)


def parse_pcu_fields(body: str) -> dict:
    data = {
        "telemetry_type": "PCU",
        "spacecraft_mode": extract_str(r"^Spacecraft Mode\s*:\s*(.+)$", body),
        "pcu_system_time": extract_str(r"^System Time\s*:\s*(.+)$", body),
        "css_x_plus_ma": extract_float(r"\bCSS X\+\s*:\s*([^\r\n]+)", body),
        "css_y_plus_ma": extract_float(r"\bCSS Y\+\s*:\s*([^\r\n]+)", body),
        "css_z_plus_ma": extract_float(r"\bCSS Z\+\s*:\s*([^\r\n]+)", body),
        "css_x_minus_ma": extract_float(r"\bCSS X-\s*:\s*([^\r\n]+)", body),
        "css_y_minus_ma": extract_float(r"\bCSS Y-\s*:\s*([^\r\n]+)", body),
        "css_z_minus_ma": extract_float(r"\bCSS Z-\s*:\s*([^\r\n]+)", body),
        "u_sol_0_v": extract_float(r"\bU_Sol\.\s*0\s*:\s*([^\r\n]+)", body),
        "i_sol_0_ma": extract_float(r"\bI_Sol\.\s*0\s*:\s*([^\r\n]+)", body),
        "u_sol_1_v": extract_float(r"\bU_Sol\.\s*1\s*:\s*([^\r\n]+)", body),
        "i_sol_1_ma": extract_float(r"\bI_Sol\.\s*1\s*:\s*([^\r\n]+)", body),
        "u_sol_2_v": extract_float(r"\bU_Sol\.\s*2\s*:\s*([^\r\n]+)", body),
        "i_sol_2_ma": extract_float(r"\bI_Sol\.\s*2\s*:\s*([^\r\n]+)", body),
        "u_umpb_v": extract_float(r"\bU_UMPB\s*:\s*([^\r\n]+)", body),
        "i_umpb_ma": extract_float(r"\bI_UMPB\s*:\s*([^\r\n]+)", body),
        "u_umbb_v": extract_float(r"\bU_UMBB\s*:\s*([^\r\n]+)", body),
        "u_vdd_v": extract_float(r"\bU_VDD\s*:\s*([^\r\n]+)", body),
        "temp_x_plus_c": extract_float(r"\bTemp_X\+\s*:\s*([^\r\n]+)", body),
        "temp_x_minus_c": extract_float(r"\bTemp_X-\s*:\s*([^\r\n]+)", body),
        "temp_y_plus_c": extract_float(r"\bTemp_Y\+\s*:\s*([^\r\n]+)", body),
        "temp_y_minus_c": extract_float(r"\bTemp_Y-\s*:\s*([^\r\n]+)", body),
        "temp_z_plus_c": extract_float(r"\bTemp_Z\+\s*:\s*([^\r\n]+)", body),
        "temp_z_minus_c": extract_float(r"\bTemp_Z-\s*:\s*([^\r\n]+)", body),
        "temp_mid_c": extract_float(r"\bTemp_Mid\s*:\s*([^\r\n]+)", body),
        "temp_aprs_c": extract_float(r"\bTemp_APRS\s*:\s*([^\r\n]+)", body),
        "temp_sband_tx_c": extract_float(r"\bTemp_SBand_Tx\s*:\s*([^\r\n]+)", body),
        "temp_voice_tx_c": extract_float(r"\bTemp_Voice Tx\s*:\s*([^\r\n]+)", body),
        "temp_ttc_a_c": extract_float(r"\bTemp_TTC A\s*:\s*([^\r\n]+)", body),
        "temp_ttc_b_c": extract_float(r"\bTemp_TTC B\s*:\s*([^\r\n]+)", body),
    }

    for idx in (0, 1, 2):
        u = data[f"u_sol_{idx}_v"]
        i_ma = data[f"i_sol_{idx}_ma"]
        data[f"p_sol_{idx}_w"] = (u * (i_ma / 1000.0)) if (u is not None and i_ma is not None) else None

    sol_w = [data[f"p_sol_{i}_w"] for i in (0, 1, 2) if data[f"p_sol_{i}_w"] is not None]
    data["p_sol_total_w"] = sum(sol_w) if sol_w else None

    for b in (1, 2, 3):
        m = re.search(
            rf"\bBattery\s+{b}\s*:\s*([-+]?\d+(?:\.\d+)?)\s*mA\s*/\s*([-+]?\d+(?:\.\d+)?)\s*V",
            body,
        )
        data[f"batt_{b}_ma"] = float(m.group(1)) if m else None
        data[f"batt_{b}_v"] = float(m.group(2)) if m else None

    for fuse in range(8):
        data[f"i_fuse_{fuse}_ma"] = extract_float(
            rf"\bI_Fuse\s*{fuse}\s*\([^)]*\)\s*:\s*([^\r\n]+)", body
        )

    return data


def parse_acs_fields(body: str) -> dict:
    data = {
        "telemetry_type": "ACS",
        "angular_momentum_raw": extract_float(
            r"^Angular Momentum\s*:\s*([^\r\n]+)", body
        ),
    }

    for axis in ("X", "Y", "Z", "LPN"):
        wheel_body_match = re.search(
            rf"^=+\s*Wheel\s+{re.escape(axis)}\s*=+\s*(.*?)"
            r"(?=^=+\s*Wheel\s+|\Z)",
            body,
            flags=re.MULTILINE | re.DOTALL | re.IGNORECASE,
        )
        wheel_body = wheel_body_match.group(1) if wheel_body_match else ""
        key = axis.lower()
        data[f"wheel_{key}_mode"] = extract_str(
            r"^\s*#?\d+\s+(.+mode on)\s*$", wheel_body
        )
        data[f"wheel_{key}_status_register"] = extract_str(
            r"^Status Register\s*:\s*([^\r\n]+)", wheel_body
        )
        data[f"wheel_{key}_angular_velocity_deg_s"] = extract_float(
            r"^Actual Angular Vel\s*:\s*([^\r\n]+)", wheel_body
        )
        data[f"wheel_{key}_angle_deg"] = extract_float(
            r"^Actual Angle\s*:\s*([^\r\n]+)", wheel_body
        )
        data[f"wheel_{key}_speed_rpm"] = extract_float(
            r"^Actual Wheel Speed\s*:\s*([^\r\n]+)", wheel_body
        )
        data[f"wheel_{key}_temperature_c"] = extract_float(
            r"^Temperature\s*:\s*([^\r\n]+)", wheel_body
        )

    return data


def parse_vas_sts_fields(body: str) -> dict:
    data = {
        "telemetry_type": "VAS_STS",
        "q1": extract_float(r"^q1\s*:\s*([^\r\n]+)", body),
        "q2": extract_float(r"^q2\s*:\s*([^\r\n]+)", body),
        "q3": extract_float(r"^q3\s*:\s*([^\r\n]+)", body),
        "q4": extract_float(r"^q4\s*:\s*([^\r\n]+)", body),
        "sts_seq_num": extract_float(r"^Sequence Number\s*:\s*([^\r\n]+)", body),
        "sts_sys_time_s": extract_float(r"^System time\s*:\s*([^\r\n]+)", body),
    }

    rpy_m = re.search(
        r"^Roll,\s*Pitch,\s*Yaw\s*\(X,Y,Z\)\s*:\s*\(\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*\)",
        body,
        flags=re.MULTILINE,
    )
    data["roll_deg"] = float(rpy_m.group(1)) if rpy_m else None
    data["pitch_deg"] = float(rpy_m.group(2)) if rpy_m else None
    data["yaw_deg"] = float(rpy_m.group(3)) if rpy_m else None

    coord_labels = {
        "Euler STS": "euler_sts",
        "Sat Y-": "sat_y_minus",
        "Sat Z-": "sat_z_minus",
        "North_AM": "north_am",
        "NorthDif Y-": "north_dif_y_minus",
        "Zenith": "zenith",
        "ZenDiff": "zen_diff",
    }
    for label, prefix in coord_labels.items():
        m = re.search(
            rf"^{re.escape(label)}\s*\(RA,DE,AZ\)\s*:\s*{RA_DE_AZ_RE.pattern}",
            body,
            flags=re.MULTILINE,
        )
        data[f"{prefix}_ra"] = float(m.group(1)) if m else None
        data[f"{prefix}_de"] = float(m.group(2)) if m else None
        data[f"{prefix}_az"] = float(m.group(3)) if m else None

    return data


def parse_css_cmd_fields(body: str) -> dict:
    return {
        "telemetry_type": "CSS_CMD",
        "css_x_plus_ma": extract_float(r"\bCSS X\+\s*:\s*([^\r\n]+)", body),
        "css_y_plus_ma": extract_float(r"\bCSS Y\+\s*:\s*([^\r\n]+)", body),
        "css_z_plus_ma": extract_float(r"\bCSS Z\+\s*:\s*([^\r\n]+)", body),
        "css_x_minus_ma": extract_float(r"\bCSS X-\s*:\s*([^\r\n]+)", body),
        "css_y_minus_ma": extract_float(r"\bCSS Y-\s*:\s*([^\r\n]+)", body),
        "css_z_minus_ma": extract_float(r"\bCSS Z-\s*:\s*([^\r\n]+)", body),
        "sun_x_plus_deg": extract_float(r"\bX\+\s*=\s*([^\r\n]+)", body),
    }


def parse_gps_fields(body: str) -> dict | None:
    if "Signed x" not in body:
        return None
    return {
        "telemetry_type": "GPS",
        "gps_week": extract_float(r"^GPS week\s*:\s*([^\r\n]+)", body),
        "gps_sow_s": extract_float(r"^GPS sec of week\s*:\s*([^\r\n]+)", body),
        "gps_utc_s": extract_float(r"^GPS UTC\s*:\s*([^\r\n]+)", body),
        "x_m": extract_float(r"^Signed x\s*:\s*([^\r\n]+)", body),
        "y_m": extract_float(r"^Signed y\s*:\s*([^\r\n]+)", body),
        "z_m": extract_float(r"^Signed z\s*:\s*([^\r\n]+)", body),
        "vx_mps": extract_float(r"^Signed Vx\s*:\s*([^\r\n]+)", body),
        "vy_mps": extract_float(r"^Signed Vy\s*:\s*([^\r\n]+)", body),
        "vz_mps": extract_float(r"^Signed Vz\s*:\s*([^\r\n]+)", body),
        "nav_status": extract_str(r"^Navigation status\s*:\s*(.+)$", body),
        "num_tracked_sat": extract_float(r"^No\.\s+of tracked sat\s*:\s*([^\r\n]+)", body),
        "pdop": extract_float(r"^PDOP\s*:\s*([^\r\n]+)", body),
    }


def parse_source_file(fp: Path) -> list[dict]:
    error_markers = ("No Respond from device", "Bad RF Link connection", "NO RF ACK")
    pass_meta = parse_pass_meta(fp.name)
    if pass_meta["source_kind"] not in {"log", "ltt"}:
        return []

    all_rows = []
    raw_text = fp.read_text(encoding="utf-8", errors="replace")

    if pass_meta["source_kind"] == "ltt":
        for parsed in parse_ltt_rows(raw_text):
            all_rows.append(
                {
                    **pass_meta,
                    "source_file": fp.name,
                    **parsed,
                }
            )
        return all_rows

    for ts, title, body in iter_blocks(raw_text):
        if any(err in body for err in error_markers):
            continue

        parsed = None
        if "PCU Tele Command" in title and "CSS X+" in body:
            parsed = parse_pcu_fields(body)
        elif "Wheel X" in body and "Actual Wheel Speed" in body:
            parsed = parse_acs_fields(body)
        elif "VAS STS" in title and "Quaternion" in body:
            parsed = parse_vas_sts_fields(body)
        elif "Get CSS Value Command" in title and "CSS X+" in body:
            parsed = parse_css_cmd_fields(body)
        elif "Read Buffer Command" in title and "Signed x" in body:
            parsed = parse_gps_fields(body)

        if parsed is not None:
            row = {
                **pass_meta,
                "source_file": fp.name,
                "timestamp_log": ts,
                **parsed,
            }
            all_rows.append(row)
    return all_rows


def exclude_timestamp_anomalies(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, int]:
    required_columns = {"timestamp_log", "pass_start_time"}
    if frame.empty or not required_columns.issubset(frame.columns):
        return frame.copy(), 0

    timestamps = pd.to_datetime(
        frame["timestamp_log"],
        format="mixed",
        errors="coerce",
    )
    pass_starts = pd.to_datetime(
        frame["pass_start_time"],
        format="mixed",
        errors="coerce",
    )
    mismatched = (
        timestamps.notna()
        & pass_starts.notna()
        & ((timestamps - pass_starts).abs() > PASS_TIMESTAMP_TOLERANCE)
    )
    return frame.loc[~mismatched].copy(), int(mismatched.sum())


def _sort_telemetry_rows(frame: pd.DataFrame) -> pd.DataFrame:
    if not frame.empty:
        frame["timestamp_log"] = pd.to_datetime(
            frame["timestamp_log"], format="mixed"
        )
        frame = frame.sort_values(
            ["ground_station", "pass_start_time", "pass_id", "timestamp_log"]
        ).reset_index(drop=True)
    return frame


def _write_csv_atomically(frame: pd.DataFrame, out_file: Path) -> None:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    temporary_file = out_file.with_name(f"{out_file.name}.tmp")
    try:
        frame.to_csv(temporary_file, index=False)
        temporary_file.replace(out_file)
    finally:
        if temporary_file.exists():
            temporary_file.unlink()


def latest_source_month(input_root: str | Path) -> Path | None:
    root = Path(input_root)
    if not root.is_dir():
        return None

    month_directories = []
    for year_directory in root.iterdir():
        if not year_directory.is_dir() or not re.fullmatch(r"\d{4}", year_directory.name):
            continue
        for month_directory in year_directory.iterdir():
            if (
                month_directory.is_dir()
                and re.fullmatch(r"\d{6}", month_directory.name)
                and month_directory.name.startswith(year_directory.name)
                and 1 <= int(month_directory.name[4:]) <= 12
            ):
                month_directories.append(month_directory)

    return max(month_directories, key=lambda path: path.name) if month_directories else None


def build_single_pass_csv(input_dir: str, output_csv: str = "all_passes_telemetry.csv"):
    in_path = Path(input_dir)
    out_file = Path(output_csv)
    if not in_path.is_dir():
        raise FileNotFoundError(f"Folder sumber tidak ditemukan: {in_path}")

    all_rows = []
    for fp in sorted(in_path.rglob("*.txt")):
        all_rows.extend(parse_source_file(fp))

    df = pd.DataFrame(all_rows)
    df, excluded_anomaly_rows = exclude_timestamp_anomalies(df)
    df = _sort_telemetry_rows(df)
    _write_csv_atomically(df, out_file)
    print(
        f"Berhasil membuat 1 file CSV: {out_file} | "
        f"Total baris: {len(df)} | Total kolom: {len(df.columns)}"
    )
    print(f"Baris timestamp anomali dikecualikan: {excluded_anomaly_rows:,}")
    return df


def update_csv_with_new_files(
    input_dir: str,
    output_csv: str,
) -> tuple[int, int, int]:
    in_path = Path(input_dir)
    out_file = Path(output_csv)
    if not in_path.is_dir():
        raise FileNotFoundError(f"Folder sumber tidak ditemukan: {in_path}")

    if out_file.exists():
        existing_rows = pd.read_csv(out_file)
        if "source_file" not in existing_rows.columns:
            raise ValueError(
                f"CSV tidak memiliki kolom source_file: {out_file}"
            )
        known_files = set(existing_rows["source_file"].dropna().astype(str))
        existing_rows, excluded_existing_rows = exclude_timestamp_anomalies(
            existing_rows
        )
    else:
        existing_rows = pd.DataFrame()
        known_files = set()
        excluded_existing_rows = 0

    source_files = {}
    for fp in sorted(in_path.rglob("*.txt")):
        if parse_pass_meta(fp.name)["source_kind"] not in {"log", "ltt"}:
            continue
        if fp.name in source_files:
            raise ValueError(
                f"Nama file sumber duplikat, pembaruan inkremental tidak aman: {fp.name}"
            )
        source_files[fp.name] = fp

    new_files = [
        fp for name, fp in source_files.items() if name not in known_files
    ]
    if not new_files:
        if excluded_existing_rows:
            existing_rows = _sort_telemetry_rows(existing_rows)
            _write_csv_atomically(existing_rows, out_file)
        return 0, 0, len(existing_rows)

    added_rows = []
    for fp in new_files:
        added_rows.extend(parse_source_file(fp))
    if not added_rows:
        if existing_rows.empty:
            raise ValueError(
                "File log/LTT ditemukan, tetapi tidak ada sampel telemetry "
                "yang dapat diparsing."
            )
        if excluded_existing_rows:
            existing_rows = _sort_telemetry_rows(existing_rows)
            _write_csv_atomically(existing_rows, out_file)
        return len(new_files), 0, len(existing_rows)

    parsed_rows, _ = exclude_timestamp_anomalies(
        pd.DataFrame(added_rows)
    )
    combined_rows = pd.concat(
        [existing_rows, parsed_rows],
        ignore_index=True,
        sort=False,
    )
    combined_rows = _sort_telemetry_rows(combined_rows)
    _write_csv_atomically(combined_rows, out_file)
    return len(new_files), len(parsed_rows), len(combined_rows)


if __name__ == "__main__":
    script_dir = Path(__file__).resolve().parent
    build_single_pass_csv(
        input_dir=str(script_dir / "2026"),
        output_csv=str(script_dir / "parsed_output" / "all_passes_telemetry.csv"),
    )
