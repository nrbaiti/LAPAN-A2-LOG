import unittest
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from daily_report import report_times
from test import (
    build_single_pass_csv,
    latest_source_month,
    parse_acs_fields,
    parse_pcu_fields,
    update_csv_with_new_files,
)
from telemetry_overview import (
    build_overview_snapshot,
    build_recent_coverage,
    prepare_overview_data,
)
from weekly_analysis import build_weekly_summary


class TelemetryParserTests(unittest.TestCase):
    def test_acs_parser_extracts_wheel_values_and_momentum(self):
        body = """\
=========================== Wheel X ===========================
Status Register    : 00100011 00110000
                     #04 Wheel/Gyro mode on
Actual Angular Vel : -0.009537 deg/sec
Actual Angle       : -007.749 deg
Actual Wheel Speed : 0000.0 rpm
Temperature        : 10.05 C

=========================== Wheel Y ===========================
Status Register    : 11100011 00110000
Actual Angular Vel : -0.068665 deg/sec
Actual Angle       : 53868.873 deg
Actual Wheel Speed : 5493.1 rpm
Temperature        : 9.08 C

=========================== Wheel Z ===========================
Status Register    : 00000000 00000000
Actual Wheel Speed : 0000.0 rpm
Temperature        : -273.15 C

=========================== Wheel LPN ===========================
Status Register    : 00000000 00000000
Actual Wheel Speed : 0000.0 rpm
Temperature        : -273.15 C

Angular Momentum   : 5446
"""

        parsed = parse_acs_fields(body)

        self.assertEqual(parsed["telemetry_type"], "ACS")
        self.assertEqual(parsed["wheel_x_mode"], "Wheel/Gyro mode on")
        self.assertEqual(parsed["wheel_x_status_register"], "00100011 00110000")
        self.assertEqual(parsed["wheel_x_speed_rpm"], 0.0)
        self.assertEqual(parsed["wheel_y_speed_rpm"], 5493.1)
        self.assertEqual(parsed["wheel_z_temperature_c"], -273.15)
        self.assertEqual(parsed["angular_momentum_raw"], 5446.0)

    def test_pcu_parser_extracts_fuse_current(self):
        parsed = parse_pcu_fields("I_Fuse 0 (Radio): 35.30 mA")

        self.assertEqual(parsed["i_fuse_0_ma"], 35.3)

    def test_incremental_update_adds_new_files_only_once(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source_dir = root / "2026"
            source_dir.mkdir()
            output_csv = root / "parsed_output" / "all.csv"
            output_csv.parent.mkdir()
            old_file = "20261208_010000log_Biak.txt"
            pd.DataFrame(
                [
                    {
                        "pass_id": "20261208_010000_Biak",
                        "pass_start_time": "2026-12-08 01:00:00",
                        "ground_station": "Biak",
                        "source_file": old_file,
                        "source_kind": "log",
                        "timestamp_log": "2026-12-08 01:00:01",
                        "telemetry_type": "PCU",
                        "css_x_plus_ma": 0.2,
                    }
                ]
            ).to_csv(output_csv, index=False)
            (source_dir / "20261209_010000log_Parepare.txt").write_text(
                "2026/12/09 01:00:00 PCU Tele Command\n"
                "System Time: 2026-12-09 01:00:00\n"
                "CSS X+: 1.0 mA\n",
                encoding="utf-8",
            )

            first_update = update_csv_with_new_files(
                str(source_dir),
                str(output_csv),
            )
            second_update = update_csv_with_new_files(
                str(source_dir),
                str(output_csv),
            )
            result = pd.read_csv(output_csv)

        self.assertEqual(first_update, (1, 1, 2))
        self.assertEqual(second_update, (0, 0, 2))
        self.assertEqual(len(result), 2)
        self.assertEqual(
            result.loc[
                result["ground_station"] == "Parepare", "css_x_plus_ma"
            ].iloc[0],
            1.0,
        )

    def test_full_build_excludes_ltt_timestamp_far_from_pass_start(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "20261021_071850ltt_Rancabungur.txt"
            source.write_text(
                "| Time | CSS_XP |\n"
                "| 2037-01-14 10:13:57 | 99.0 |\n"
                "| 2026-10-21 07:19:00 | 1.0 |\n",
                encoding="utf-8",
            )
            output = root / "parsed_output" / "all.csv"

            result = build_single_pass_csv(str(root), str(output))

            self.assertEqual(len(result), 1)
            self.assertEqual(result.iloc[0]["timestamp_log"], pd.Timestamp("2026-10-21 07:19:00"))
            self.assertEqual(pd.read_csv(output).iloc[0]["ltt_css_xp"], 1.0)

    def test_incremental_update_removes_anomaly_already_in_csv(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source_dir = root / "2026"
            source_dir.mkdir()
            output_csv = root / "parsed_output" / "all.csv"
            output_csv.parent.mkdir()
            pd.DataFrame(
                [
                    {
                        "pass_id": "20261021_071850_Rancabungur",
                        "pass_start_time": "2026-10-21 07:18:50",
                        "source_file": "20261021_071850ltt_Rancabungur.txt",
                        "timestamp_log": "2037-01-14 10:13:57",
                        "telemetry_type": "LTT",
                    }
                ]
            ).to_csv(output_csv, index=False)

            result = update_csv_with_new_files(str(source_dir), str(output_csv))
            refreshed = pd.read_csv(output_csv)

        self.assertEqual(result, (0, 0, 0))
        self.assertTrue(refreshed.empty)

    def test_latest_source_month_tracks_newest_available_month(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            december = root / "2026" / "202612"
            november = root / "2026" / "202611"
            december.mkdir(parents=True)
            november.mkdir(parents=True)

            self.assertEqual(latest_source_month(root), december)

            january = root / "2027" / "202701"
            january.mkdir(parents=True)

            self.assertEqual(latest_source_month(root), january)


class DailyReportTimeTests(unittest.TestCase):
    def test_uses_pcu_system_time_and_otherwise_log_timestamp(self):
        data = pd.DataFrame(
            {
                "telemetry_type": ["PCU", "LTT"],
                "timestamp_log": [
                    "2026-11-23 06:10:00",
                    "2026-11-23 06:11:00",
                ],
                "pcu_system_time": [
                    "2026-11-23 06:10:03",
                    None,
                ],
            }
        )

        actual = report_times(data)

        self.assertEqual(str(actual.iloc[0]), "2026-11-23 06:10:03")
        self.assertEqual(str(actual.iloc[1]), "2026-11-23 06:11:00")


class WeeklyAnalysisTests(unittest.TestCase):
    def test_builds_monday_to_sunday_medians_and_calendar_week_changes(self):
        frame = pd.DataFrame(
            {
                "report_time": [
                    "2026-01-05 10:00:00",
                    "2026-01-06 10:00:00",
                    "2026-01-12 10:00:00",
                    "2026-01-26 10:00:00",
                    "2037-01-14 10:13:57",
                ],
                "pass_start_time": [
                    "2026-01-05 10:00:00",
                    "2026-01-05 10:00:00",
                    "2026-01-12 10:00:00",
                    "2026-01-26 10:00:00",
                    "2026-10-21 07:18:50",
                ],
                "telemetry_type": ["PCU"] * 5,
                "pass_id": ["pass-1", "pass-2", "pass-3", "pass-4", "pass-5"],
                "sample": [1.0, 3.0, 4.0, 8.0, 999.0],
            }
        )

        summary, excluded_rows = build_weekly_summary(frame, "sample")
        weeks = summary.set_index("week_start")

        self.assertEqual(excluded_rows, 1)
        self.assertEqual(weeks.loc[pd.Timestamp("2026-01-05"), "sample_count"], 2)
        self.assertEqual(weeks.loc[pd.Timestamp("2026-01-05"), "median_value"], 2.0)
        self.assertEqual(weeks.loc[pd.Timestamp("2026-01-12"), "median_change"], 2.0)
        self.assertEqual(
            weeks.loc[pd.Timestamp("2026-01-12"), "median_change_percent"],
            100.0,
        )
        self.assertEqual(weeks.loc[pd.Timestamp("2026-01-19"), "sample_count"], 0)
        self.assertTrue(pd.isna(weeks.loc[pd.Timestamp("2026-01-26"), "median_change"]))

    def test_zero_previous_median_has_no_percentage_change(self):
        frame = pd.DataFrame(
            {
                "report_time": ["2026-01-05", "2026-01-12"],
                "telemetry_type": ["PCU", "PCU"],
                "pass_id": ["pass-1", "pass-2"],
                "sample": [0.0, 5.0],
            }
        )

        summary, excluded_rows = build_weekly_summary(frame, "sample")

        self.assertEqual(excluded_rows, 0)
        self.assertTrue(pd.isna(summary.iloc[1]["median_change_percent"]))
        self.assertEqual(summary.iloc[1]["median_change"], 5.0)


class TelemetryOverviewTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(
            {
                "telemetry_type": ["PCU", "PCU", "GPS", "PCU"],
                "timestamp_log": [
                    "2026-01-01 10:00:00",
                    "2026-01-07 10:00:00",
                    "2026-01-07 11:00:00",
                    "2037-01-14 10:13:57",
                ],
                "pcu_system_time": [None, "2026-01-07 10:01:00", None, None],
                "pass_start_time": [
                    "2026-01-01 10:00:00",
                    "2026-01-07 10:00:00",
                    "2026-01-07 10:30:00",
                    "2026-10-21 07:18:50",
                ],
                "pass_id": ["pass-1", "pass-2", "pass-2", "pass-3"],
                "ground_station": ["Biak", "Biak", "Biak", "Biak"],
                "p_sol_total_w": [1.0, 3.0, None, 999.0],
                "p_sol_0_w": [2.0, None, None, 999.0],
                "pdop": [None, None, 2.5, None],
            }
        )

    def test_overview_excludes_anomalous_time_and_uses_pcu_system_time(self):
        overview, latest_time, excluded_rows = prepare_overview_data(self.data)

        self.assertEqual(excluded_rows, 1)
        self.assertEqual(latest_time, pd.Timestamp("2026-01-07 11:00:00"))
        self.assertEqual(len(overview), 3)
        self.assertEqual(
            overview.loc[overview["telemetry_type"] == "PCU", "report_time"].max(),
            pd.Timestamp("2026-01-07 10:01:00"),
        )

    def test_snapshot_shows_latest_reading_with_station_and_pass(self):
        overview, _, _ = prepare_overview_data(self.data)

        snapshot = build_overview_snapshot(overview)
        latest_panel = snapshot[
            (snapshot["Sistem"] == "PCU")
            & (snapshot["Parameter"] == "Total daya panel surya [W]")
        ].iloc[0]
        gps_pdop = snapshot[
            (snapshot["Sistem"] == "GPS") & (snapshot["Parameter"] == "GPS PDOP")
        ].iloc[0]
        latest_panel_1 = snapshot[
            (snapshot["Sistem"] == "PCU")
            & (snapshot["Parameter"] == "Panel surya 1 [W]")
        ].iloc[0]

        self.assertEqual(latest_panel["Nilai terakhir"], "3.0")
        self.assertEqual(latest_panel["Stasiun"], "Biak")
        self.assertEqual(latest_panel["Pass"], "pass-2")
        self.assertEqual(gps_pdop["Nilai terakhir"], "2.5")
        self.assertEqual(latest_panel_1["Nilai terakhir"], "2.0")
        self.assertEqual(
            latest_panel_1["Waktu"],
            pd.Timestamp("2026-01-01 10:00:00"),
        )

    def test_recent_coverage_has_seven_days_and_counts_each_subsystem(self):
        overview, latest_time, _ = prepare_overview_data(self.data)

        coverage = build_recent_coverage(overview, latest_time)
        coverage_by_day = coverage.set_index("Hari")

        self.assertEqual(len(coverage), 7)
        self.assertEqual(
            coverage_by_day.loc[pd.Timestamp("2026-01-07"), "PCU"],
            1,
        )
        self.assertEqual(
            coverage_by_day.loc[pd.Timestamp("2026-01-07"), "GPS"],
            1,
        )


if __name__ == "__main__":
    unittest.main()
