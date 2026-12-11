"""Automated validation of the KPNB data preparation pipeline."""

import csv
import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path

from src.data.loader import read_sheet
from src.data.normalizer import normalize_project
from src.data.validator import (
    EN_DASH,
    NOT_ALLOWED,
    PORT_CODES,
    UNDEFINED_TARIFF,
    assert_close,
    compute_r1_reference,
    nm_to_km,
    source_hash_mismatches,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


class DataPreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temp_directory = tempfile.TemporaryDirectory()
        cls.processed_dir = Path(cls.temp_directory.name) / "processed"
        cls.report = normalize_project(PROJECT_ROOT / "data" / "raw", cls.processed_dir)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temp_directory.cleanup()

    def test_demand_total_and_row_column_balance(self) -> None:
        demand = read_csv(self.processed_dir / "demand_matrix_clean.csv")
        self.assertEqual(len(demand), 9)
        row_totals = [sum(int(row[port]) for port in PORT_CODES) for row in demand]
        column_totals = {
            port: sum(int(row[port]) for row in demand) for port in PORT_CODES
        }
        self.assertEqual(sum(row_totals), 828)
        self.assertEqual(sum(column_totals.values()), 828)
        self.assertEqual(sum(row_totals), sum(column_totals.values()))

    def test_demand_source_status_is_preserved(self) -> None:
        status = read_csv(self.processed_dir / "demand_matrix_status.csv")
        self.assertEqual(len(status), 81)
        missing_demand = [
            row for row in status if row["normalization_status"] == "no_demand_dash"
        ]
        self.assertEqual(len(missing_demand), 41)
        self.assertTrue(all(row["source_value"] == "\u2013" for row in missing_demand))

    def test_port_count_and_code_consistency(self) -> None:
        demand = read_csv(self.processed_dir / "demand_matrix_clean.csv")
        ports = read_csv(self.processed_dir / "port_master_clean.csv")
        self.assertEqual([row["Origin"] for row in demand], list(PORT_CODES))
        self.assertEqual([row["port_code"] for row in ports], list(PORT_CODES))
        self.assertEqual(len(PORT_CODES), 9)

    def test_distance_is_symmetric_and_diagonal_is_zero(self) -> None:
        rows = read_csv(self.processed_dir / "distance_matrix_clean.csv")
        matrix = {
            row["From/To"]: {port: float(row[port]) for port in PORT_CODES}
            for row in rows
        }
        for origin in PORT_CODES:
            self.assertEqual(matrix[origin][origin], 0)
            for destination in PORT_CODES:
                self.assertEqual(
                    matrix[origin][destination], matrix[destination][origin]
                )

    def test_distance_conversion_uses_pdf_value(self) -> None:
        self.assertAlmostEqual(nm_to_km(1), 1.852)
        self.assertAlmostEqual(nm_to_km(2435), 4509.62)

    def test_financial_parameters_keep_raw_and_normalized_values(self) -> None:
        with (self.processed_dir / "financial_parameters_clean.json").open(
            "r", encoding="utf-8"
        ) as source:
            data = json.load(source)
        parameters = data["parameters"]
        self.assertEqual(
            parameters["distance_conversion_km_per_nm"]["raw_workbook_value"], 1852
        )
        self.assertEqual(
            parameters["distance_conversion_km_per_nm"]["normalized_value"], 1.852
        )
        self.assertEqual(
            parameters["co2_emission_factor"]["raw_workbook_value"], 3114
        )
        self.assertEqual(
            parameters["co2_emission_factor"]["normalized_value"], 3.114
        )
        self.assertEqual(len(data["corrections"]), 2)

    def test_tariff_cells_are_numeric_or_undefined(self) -> None:
        rows = read_csv(self.processed_dir / "freight_tariff_clean.csv")
        cells = [row[port] for row in rows for port in PORT_CODES]
        self.assertEqual(len(cells), 81)
        self.assertEqual(cells.count(UNDEFINED_TARIFF), 41)
        for value in cells:
            if value != UNDEFINED_TARIFF:
                float(value)

    def test_all_od_pairs_match_source_demand_tariff_and_status(self) -> None:
        raw_dir = PROJECT_ROOT / "data" / "raw"
        demand_source = read_sheet(raw_dir / "demand_matrix.xlsx", "Demand_OD")
        tariff_source = read_sheet(raw_dir / "financial_data.xlsx", "Freight_Tariff")
        demand_clean = read_csv(self.processed_dir / "demand_matrix_clean.csv")
        tariff_clean = read_csv(self.processed_dir / "freight_tariff_clean.csv")
        status_rows = read_csv(self.processed_dir / "demand_matrix_status.csv")

        demand_by_pair = {
            (row["Origin"], port): float(row[port])
            for row in demand_clean
            for port in PORT_CODES
        }
        tariff_by_pair = {
            (row["Origin/Destination"], port): row[port]
            for row in tariff_clean
            for port in PORT_CODES
        }
        status_by_pair = {
            (row["origin"], row["destination"]): row
            for row in status_rows
        }
        self.assertEqual(len(demand_by_pair), 81)
        self.assertEqual(len(tariff_by_pair), 81)
        self.assertEqual(len(status_by_pair), 81)

        for row_index, origin in enumerate(PORT_CODES, start=1):
            for column_index, destination in enumerate(PORT_CODES, start=1):
                pair = (origin, destination)
                raw_demand = demand_source[row_index][column_index]
                raw_tariff = tariff_source[row_index][column_index]
                status = status_by_pair[pair]

                if raw_demand == EN_DASH:
                    self.assertEqual(demand_by_pair[pair], 0, pair)
                    self.assertEqual(status["normalization_status"], "no_demand_dash", pair)
                    self.assertEqual(status["source_value"], EN_DASH, pair)
                else:
                    expected_demand = float(raw_demand)
                    self.assertEqual(demand_by_pair[pair], expected_demand, pair)
                    expected_status = (
                        "numeric_source_zero"
                        if expected_demand == 0
                        else "numeric_source"
                    )
                    self.assertEqual(status["normalization_status"], expected_status, pair)
                    self.assertEqual(status["source_value"], str(raw_demand), pair)

                if raw_tariff == EN_DASH:
                    self.assertEqual(tariff_by_pair[pair], UNDEFINED_TARIFF, pair)
                else:
                    self.assertEqual(float(tariff_by_pair[pair]), float(raw_tariff), pair)

                if isinstance(raw_demand, (int, float)) and raw_demand > 0:
                    self.assertNotEqual(tariff_by_pair[pair], UNDEFINED_TARIFF, pair)
                if raw_demand == EN_DASH:
                    self.assertEqual(tariff_by_pair[pair], UNDEFINED_TARIFF, pair)

    def test_l_trb_handling_is_not_allowed(self) -> None:
        rows = read_csv(self.processed_dir / "port_handling_time_clean.csv")
        l_row = next(row for row in rows if row["vessel_type"] == "L")
        self.assertEqual(l_row["TRB"], NOT_ALLOWED)

    def test_all_candidate_routes_are_parsed(self) -> None:
        with (self.processed_dir / "candidate_routes_clean.json").open(
            "r", encoding="utf-8"
        ) as source:
            routes = json.load(source)
        self.assertEqual(
            [route["route_code"] for route in routes],
            [f"R{index}" for index in range(1, 9)],
        )
        for route in routes:
            self.assertTrue(route["departure_order"])
            self.assertTrue(route["visit_sequence_before_return"])
            self.assertTrue(
                set(route["full_round_trip_sequence"]).issubset(PORT_CODES)
            )

    def test_every_candidate_route_matches_source_attributes(self) -> None:
        source_rows = read_sheet(
            PROJECT_ROOT / "data" / "raw" / "route_data.xlsx",
            "Candidate_Routes",
        )
        with (self.processed_dir / "candidate_routes_clean.json").open(
            "r", encoding="utf-8"
        ) as source:
            clean_routes = json.load(source)
        clean_by_code = {route["route_code"]: route for route in clean_routes}
        self.assertEqual(len(clean_by_code), 8)

        for source_row in source_rows[1:]:
            route_code = source_row[0]
            route = clean_by_code[route_code]
            expected_departure = [
                code.strip() for code in source_row[2].split(EN_DASH)
            ]
            return_marker = re.search(
                r"\(kembali ke\s+([A-Z]{3})\)\s*$",
                source_row[3],
            )
            self.assertIsNotNone(return_marker, route_code)
            visit_text = source_row[3][: return_marker.start()]
            visit_text = re.sub(r"\s*\u2013\s*$", "", visit_text).strip()
            expected_visits = [
                code.strip() for code in visit_text.split(EN_DASH)
            ]
            expected_return = return_marker.group(1)

            self.assertEqual(route["route_name"], source_row[1], route_code)
            self.assertEqual(route["departure_order"], expected_departure, route_code)
            self.assertEqual(
                route["visit_sequence_before_return"], expected_visits, route_code
            )
            self.assertEqual(route["return_to_origin"], expected_return, route_code)
            self.assertEqual(
                route["full_round_trip_sequence"],
                expected_visits + [expected_return],
                route_code,
            )

    def test_all_baseline_routes_match_source_attributes(self) -> None:
        source_rows = read_sheet(
            PROJECT_ROOT / "data" / "raw" / "route_data.xlsx",
            "Baseline_Routes",
        )
        clean_rows = read_csv(self.processed_dir / "baseline_routes_clean.csv")
        clean_by_code = {row["route_code"]: row for row in clean_rows}
        self.assertEqual(set(clean_by_code), {"R1", "R7"})
        self.assertEqual(len(clean_rows), len(source_rows) - 1)

        for source_row in source_rows[1:]:
            route_code = source_row[0]
            clean = clean_by_code[route_code]
            vessel = re.fullmatch(r"\s*([SML])\s*\((\d+)\s*TEU\)\s*", source_row[2])
            frequency = re.fullmatch(
                r"\s*(\d+)\s*x\s*/\s*Minggu\s*",
                source_row[4],
                re.IGNORECASE,
            )
            self.assertIsNotNone(vessel, route_code)
            self.assertIsNotNone(frequency, route_code)
            self.assertEqual(
                json.loads(clean["port_sequence_json"]),
                [code.strip() for code in source_row[1].split(EN_DASH)],
                route_code,
            )
            self.assertEqual(clean["vessel_type"], vessel.group(1), route_code)
            self.assertEqual(int(clean["capacity_teu"]), int(vessel.group(2)), route_code)
            self.assertEqual(float(clean["speed_kn"]), float(source_row[3]), route_code)
            self.assertEqual(
                int(clean["frequency_round_trips_per_week"]),
                int(frequency.group(1)),
                route_code,
            )
            self.assertEqual(float(clean["round_trip_days"]), float(source_row[5]), route_code)
            self.assertEqual(
                float(clean["vessels_required"]), float(source_row[6]), route_code
            )
            self.assertEqual(
                float(clean["one_way_transit_days"]), float(source_row[7]), route_code
            )

    def test_source_hashes_match_and_detect_modified_copy(self) -> None:
        with (self.processed_dir / "data_quality_report.json").open(
            "r", encoding="utf-8"
        ) as source:
            report = json.load(source)
        expected_hashes = report["source_files_sha256"]
        self.assertEqual(
            source_hash_mismatches(PROJECT_ROOT, expected_hashes),
            [],
        )

        source_name = "demand_matrix.xlsx"
        with tempfile.TemporaryDirectory() as temporary:
            temporary_root = Path(temporary)
            copied_source = temporary_root / "data" / "raw" / source_name
            copied_source.parent.mkdir(parents=True)
            shutil.copyfile(PROJECT_ROOT / "data" / "raw" / source_name, copied_source)
            copied_source.write_bytes(copied_source.read_bytes() + b"changed")
            mismatches = source_hash_mismatches(
                temporary_root, {source_name: expected_hashes[source_name]}
            )
        self.assertEqual([item["source"] for item in mismatches], [source_name])
        self.assertNotEqual(
            mismatches[0]["actual_sha256"],
            mismatches[0]["expected_sha256"],
        )

    def test_operational_provenance_covers_source_parameters(self) -> None:
        provenance_path = self.processed_dir / "operational_parameter_provenance.json"
        self.assertTrue(provenance_path.is_file())
        with provenance_path.open("r", encoding="utf-8") as source:
            provenance = json.load(source)
        records = provenance["records"]
        self.assertEqual(provenance["record_count"], 159)
        required_fields = {
            "parameter_name",
            "entity",
            "source_value",
            "normalized_value",
            "unit",
            "source_file",
            "worksheet",
            "source_cell",
            "normalization_note",
        }
        for record in records:
            self.assertTrue(required_fields.issubset(record))
            self.assertTrue(record["source_file"])
            self.assertTrue(record["worksheet"])
            self.assertTrue(record["source_cell"])
            self.assertTrue(record["unit"])
        unavailable = next(
            record
            for record in records
            if record["parameter_name"] == "handling_time_hours_per_call"
            and record["entity"] == "L/TRB"
        )
        self.assertEqual(unavailable["source_value"], EN_DASH)
        self.assertEqual(unavailable["normalized_value"], NOT_ALLOWED)
        report_datasets = self.report["datasets"]
        self.assertEqual(
            report_datasets["operational_parameter_provenance.json"]["rows"],
            159,
        )

    def test_r1_reference_calculations(self) -> None:
        distance_rows = read_csv(self.processed_dir / "distance_matrix_clean.csv")
        distances = {
            (row["From/To"], port): float(row[port])
            for row in distance_rows
            for port in PORT_CODES
        }
        handling_rows = read_csv(self.processed_dir / "port_handling_time_clean.csv")
        l_row = next(row for row in handling_rows if row["vessel_type"] == "L")
        handling = {
            port: float(l_row[port]) for port in PORT_CODES if l_row[port] != NOT_ALLOWED
        }
        vessels = read_csv(self.processed_dir / "vessel_specification_clean.csv")
        l_14 = next(
            row
            for row in vessels
            if row["vessel_type"] == "L" and float(row["speed_kn"]) == 14
        )
        result = compute_r1_reference(
            distances,
            handling,
            float(l_14["sea_fuel_ton_per_day"]),
            float(l_14["berth_fuel_ton_per_day"]),
        )
        self.assertEqual(result["one_way_distance_nm"], 2435)
        self.assertEqual(result["round_trip_distance_nm"], 4870)
        assert_close(result["round_trip_days"], 25.994, "R1 round-trip days", 0.0005)
        self.assertEqual(result["vessels_required"], 4)
        assert_close(result["one_way_transit_days"], 14.164, "R1 transit", 0.0005)
        assert_close(result["fuel_per_round_trip_tons"], 244.616, "R1 fuel", 0.0005)

    def test_baseline_route_file_retains_r1(self) -> None:
        baseline = read_csv(self.processed_dir / "baseline_routes_clean.csv")
        r1 = next(row for row in baseline if row["route_code"] == "R1")
        self.assertEqual(r1["vessel_type"], "L")
        self.assertEqual(r1["capacity_teu"], "500")
        self.assertEqual(r1["speed_kn"], "14")
        self.assertEqual(r1["vessels_required"], "4")

    def test_quality_report_records_key_checks(self) -> None:
        self.assertEqual(self.report["validations"]["demand_total_teu_per_week"], 828)
        self.assertEqual(self.report["validations"]["port_count"], 9)
        self.assertEqual(self.report["validations"]["candidate_route_count"], 8)
        self.assertEqual(self.report["errors"], [])
        self.assertEqual(len(self.report["warnings"]), 2)


if __name__ == "__main__":
    unittest.main()
