import unittest
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from daily_report import _report_times
from test import (
    latest_source_month,
    parse_acs_fields,
    parse_pcu_fields,
    update_csv_with_new_files,
)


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

        actual = _report_times(data)

        self.assertEqual(str(actual.iloc[0]), "2026-11-23 06:10:03")
        self.assertEqual(str(actual.iloc[1]), "2026-11-23 06:11:00")


if __name__ == "__main__":
    unittest.main()
