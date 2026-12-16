from __future__ import annotations

import pandas as pd


def report_times(data: pd.DataFrame) -> pd.Series:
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
