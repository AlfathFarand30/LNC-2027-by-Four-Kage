"""Tests for the Calculation Engine Phase 1 input and unit foundations."""

import tempfile
import unittest
from pathlib import Path

from src.calculations.models import DemandSourceStatus, HandlingStatus, TariffStatus
from src.calculations.units import (
    billion_rupiah_to_million,
    co2_tons_to_kg,
    days_to_hours,
    fuel_to_co2_tons,
    hours_to_days,
    km_to_nm,
    million_rupiah_to_rupiah,
    nm_to_km,
)
from src.data.processed_loader import (
    ProcessedDataError,
    load_processed_data,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


class ProcessedInputSnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.snapshot = load_processed_data(PROCESSED_DIR)

    def test_complete_processed_snapshot_loads(self) -> None:
        self.assertEqual(len(self.snapshot.demand_records), 81)
        self.assertEqual(len(self.snapshot.tariff_records), 81)
        self.assertEqual(len(self.snapshot.ports), 9)
        self.assertEqual(len(self.snapshot.port_handling_times), 27)
        self.assertEqual(len(self.snapshot.vessel_specifications), 9)
        self.assertEqual(len(self.snapshot.fleet_costs), 3)
        self.assertEqual(len(self.snapshot.candidate_routes), 8)
        self.assertEqual(len(self.snapshot.baseline_routes), 2)

    def test_total_demand_and_port_codes(self) -> None:
        self.assertEqual(
            sum(record.demand_teu_per_week for record in self.snapshot.demand_records),
            828,
        )
        row_totals = {
            port.port_code: sum(
                record.demand_teu_per_week
                for record in self.snapshot.demand_records
                if record.origin == port.port_code
            )
            for port in self.snapshot.ports
        }
        column_totals = {
            port.port_code: sum(
                record.demand_teu_per_week
                for record in self.snapshot.demand_records
                if record.destination == port.port_code
            )
            for port in self.snapshot.ports
        }
        self.assertEqual(sum(row_totals.values()), sum(column_totals.values()))
        self.assertEqual(
            tuple(port.port_code for port in self.snapshot.ports),
            self.snapshot.distance_matrix.port_codes,
        )

    def test_distance_matrix_is_symmetric_with_zero_diagonal(self) -> None:
        matrix = self.snapshot.distance_matrix
        for origin in matrix.port_codes:
            self.assertEqual(matrix.distance_nm(origin, origin), 0)
            for destination in matrix.port_codes:
                self.assertEqual(
                    matrix.distance_nm(origin, destination),
                    matrix.distance_nm(destination, origin),
                )

    def test_tariff_undefined_is_not_numeric_zero(self) -> None:
        undefined = [
            record
            for record in self.snapshot.tariff_records
            if record.status is TariffStatus.UNDEFINED
        ]
        self.assertTrue(undefined)
        self.assertTrue(all(record.amount_million_idr_per_teu is None for record in undefined))
        self.assertTrue(
            all(
                record.status is TariffStatus.DEFINED
                and record.amount_million_idr_per_teu is not None
                for record in self.snapshot.tariff_records
                if record.amount_million_idr_per_teu is not None
            )
        )

    def test_all_od_statuses_match_demand_and_tariff_availability(self) -> None:
        demands = {
            (record.origin, record.destination): record
            for record in self.snapshot.demand_records
        }
        tariffs = {
            (record.origin, record.destination): record
            for record in self.snapshot.tariff_records
        }
        self.assertEqual(set(demands), set(tariffs))
        for pair, demand in demands.items():
            tariff = tariffs[pair]
            if demand.source_status is DemandSourceStatus.NO_DEMAND_DASH:
                self.assertEqual(demand.demand_teu_per_week, 0)
                self.assertIs(tariff.status, TariffStatus.UNDEFINED)
                self.assertIsNone(tariff.amount_million_idr_per_teu)
            else:
                self.assertIs(tariff.status, TariffStatus.DEFINED)
                self.assertIsNotNone(tariff.amount_million_idr_per_teu)

    def test_l_trb_handling_remains_not_allowed(self) -> None:
        handling = {
            (record.vessel_type, record.port_code): record
            for record in self.snapshot.port_handling_times
        }
        prohibited = handling[("L", "TRB")]
        self.assertIs(prohibited.status, HandlingStatus.NOT_ALLOWED)
        self.assertIsNone(prohibited.hours_per_call)

    def test_routes_and_baseline_attributes_are_loaded(self) -> None:
        self.assertEqual(
            tuple(route.route_code for route in self.snapshot.candidate_routes),
            tuple(f"R{number}" for number in range(1, 9)),
        )
        self.assertEqual(
            tuple(route.route_code for route in self.snapshot.baseline_routes),
            ("R1", "R7"),
        )
        for route in self.snapshot.candidate_routes:
            self.assertEqual(
                route.full_round_trip_sequence,
                route.visit_sequence_before_return + (route.return_to_origin,),
            )

    def test_financial_parameters_and_provenance_are_available(self) -> None:
        financial = self.snapshot.financial_parameters
        self.assertEqual(financial.distance_conversion_km_per_nm.raw_workbook_value, 1852)
        self.assertEqual(financial.distance_conversion_km_per_nm.normalized_value, 1.852)
        self.assertEqual(financial.co2_emission_factor.raw_workbook_value, 3114)
        self.assertEqual(financial.co2_emission_factor.normalized_value, 3.114)
        self.assertEqual(len(self.snapshot.operational_provenance), 159)
        record = self.snapshot.operational_provenance[0]
        self.assertTrue(record.source_file)
        self.assertTrue(record.worksheet)
        self.assertTrue(record.source_cell)
        self.assertTrue(self.snapshot.source_hashes)

    def test_operational_configuration_uses_normalized_parameters(self) -> None:
        configuration = self.snapshot.operational_configuration
        self.assertEqual(configuration.maximum_slot_utilization_fraction, 0.95)
        self.assertEqual(configuration.operating_weeks_per_year, 52)
        self.assertEqual(configuration.operating_days_per_year, 365)

    def test_missing_processed_files_produce_an_informative_error(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            with self.assertRaisesRegex(ProcessedDataError, "demand_matrix_clean.csv"):
                load_processed_data(temporary_directory)


class UnitConversionTests(unittest.TestCase):
    def test_distance_conversion_uses_documented_nm_factor(self) -> None:
        self.assertAlmostEqual(nm_to_km(1), 1.852)
        self.assertAlmostEqual(km_to_nm(1.852), 1.0)
        self.assertAlmostEqual(nm_to_km(2435), 4509.62)

    def test_time_and_emissions_conversions(self) -> None:
        self.assertAlmostEqual(hours_to_days(24), 1.0)
        self.assertAlmostEqual(days_to_hours(2), 48.0)
        self.assertAlmostEqual(fuel_to_co2_tons(2), 6.228)
        self.assertAlmostEqual(co2_tons_to_kg(1), 1000.0)

    def test_rupiah_conversions(self) -> None:
        self.assertAlmostEqual(million_rupiah_to_rupiah(2.5), 2_500_000)
        self.assertAlmostEqual(billion_rupiah_to_million(2.5), 2500)


if __name__ == "__main__":
    unittest.main()
