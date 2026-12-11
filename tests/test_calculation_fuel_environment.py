
"""Tests for Phase 4.2A fuel and environmental calculations."""

from dataclasses import replace
from pathlib import Path
import math
import unittest

from src.calculations.cargo_calculator import allocate_snapshot_cargo
from src.calculations.emissions_calculator import (
    calculate_environmental_performance,
)
from src.calculations.fuel_calculator import (
    FuelCalculationError,
    calculate_fuel_consumption,
)
from src.calculations.models import (
    AllocationNetworkScope,
    EnvironmentalMetricStatus,
    FuelConsumptionReport,
    VesselSpecification,
)
from src.calculations.route_calculator import calculate_baseline_routes
from src.calculations.schedule import calculate_snapshot_schedule
from src.calculations.units import (
    CO2_TONS_PER_FUEL_TON,
    FuelTons,
    KM_PER_NM,
    WEEKS_PER_YEAR,
    co2_tons_to_kg,
    fuel_to_co2_tons,
)
from src.data.processed_loader import load_processed_data
from src.data.validator import compute_r1_reference


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class FuelAndEnvironmentalCalculationTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.snapshot = load_processed_data(
            PROJECT_ROOT / "data" / "processed"
        )

        cls.routes = calculate_baseline_routes(cls.snapshot)

        configurations = {
            route.route_code: route
            for route in cls.snapshot.baseline_routes
        }

        cls.schedules = tuple(
            calculate_snapshot_schedule(
                route,
                cls.snapshot,
                configurations[route.route_code].vessel_type,
                configurations[route.route_code].speed_kn,
                configurations[
                    route.route_code
                ].frequency_round_trips_per_week,
            )
            for route in cls.routes
        )

        cls.cargo = allocate_snapshot_cargo(
            cls.snapshot,
            cls.routes,
            cls.schedules,
            network_scope=AllocationNetworkScope.BASELINE,
        )

    def _specification(
        self,
        vessel_type: str,
        speed_kn: float,
    ) -> VesselSpecification:
        return next(
            specification
            for specification in self.snapshot.vessel_specifications
            if specification.vessel_type == vessel_type
            and specification.speed_kn == speed_kn
        )

    # =========================================================
    # FUEL CALCULATION TESTS
    # =========================================================

    def test_single_round_trip_uses_sea_and_berth_rates_once(self) -> None:
        schedule = replace(
            self.schedules[0],
            round_trip_sailing_hours=24,
            round_trip_handling_hours=12,
            frequency_round_trips_per_week=1,
        )

        specification = self._specification(
            schedule.vessel_type,
            schedule.speed_kn,
        )

        report = calculate_fuel_consumption(
            self.snapshot,
            (schedule,),
        )

        result = report.route_results[0]

        expected_sea = (
            float(specification.sea_fuel_ton_per_day) * 24 / 24
        )

        expected_berth = (
            float(specification.berth_fuel_ton_per_day) * 12 / 24
        )

        self.assertAlmostEqual(
            result.sea_fuel_tons_per_round_trip,
            expected_sea,
        )

        self.assertAlmostEqual(
            result.berth_fuel_tons_per_round_trip,
            expected_berth,
        )

        self.assertAlmostEqual(
            result.fuel_tons_per_round_trip,
            expected_sea + expected_berth,
        )

    def test_weekly_and_annual_totals_use_frequency_and_52_weeks(self) -> None:
        schedules = (
            replace(
                self.schedules[0],
                round_trip_sailing_hours=24,
                round_trip_handling_hours=24,
                frequency_round_trips_per_week=2,
            ),
            replace(
                self.schedules[1],
                round_trip_sailing_hours=48,
                round_trip_handling_hours=12,
                frequency_round_trips_per_week=3,
            ),
        )

        report = calculate_fuel_consumption(
            self.snapshot,
            schedules,
        )

        weekly_sum = sum(
            result.weekly_fuel_tons
            for result in report.route_results
        )

        self.assertEqual(
            report.operating_weeks_per_year,
            WEEKS_PER_YEAR,
        )

        self.assertAlmostEqual(
            report.total_weekly_fuel_tons,
            weekly_sum,
        )

        self.assertAlmostEqual(
            report.total_annual_fuel_tons,
            report.total_weekly_fuel_tons * WEEKS_PER_YEAR,
        )

    def test_supported_vessel_classes_and_speeds_use_exact_table_rates(self) -> None:
        template = self.schedules[0]

        schedules = tuple(
            replace(
                template,
                route_code=f"SYN-{index}",
                vessel_type=specification.vessel_type,
                speed_kn=specification.speed_kn,
                round_trip_sailing_hours=24,
                round_trip_handling_hours=24,
                frequency_round_trips_per_week=1,
            )
            for index, specification in enumerate(
                self.snapshot.vessel_specifications
            )
        )

        report = calculate_fuel_consumption(
            self.snapshot,
            schedules,
        )

        self.assertEqual(
            len(report.route_results),
            9,
        )

        for result, schedule in zip(
            report.route_results,
            schedules,
        ):
            specification = self._specification(
                schedule.vessel_type,
                schedule.speed_kn,
            )

            expected = (
                float(specification.sea_fuel_ton_per_day)
                + float(specification.berth_fuel_ton_per_day)
            )

            with self.subTest(
                vessel=schedule.vessel_type,
                speed=schedule.speed_kn,
            ):
                self.assertAlmostEqual(
                    result.fuel_tons_per_round_trip,
                    expected,
                )

    def test_zero_frequency_has_zero_weekly_and_annual_fuel(self) -> None:
        schedule = replace(
            self.schedules[0],
            frequency_round_trips_per_week=0,
        )

        report = calculate_fuel_consumption(
            self.snapshot,
            (schedule,),
        )

        self.assertGreater(
            report.route_results[0].fuel_tons_per_round_trip,
            0,
        )

        self.assertEqual(
            report.route_results[0].weekly_fuel_tons,
            0,
        )

        self.assertEqual(
            report.route_results[0].annual_fuel_tons,
            0,
        )

        self.assertEqual(
            report.total_annual_fuel_tons,
            0,
        )

    def test_unsupported_speed_is_rejected(self) -> None:
        schedule = replace(
            self.schedules[0],
            speed_kn=14.5,
        )

        with self.assertRaisesRegex(
            FuelCalculationError,
            "no processed fuel rate",
        ):
            calculate_fuel_consumption(
                self.snapshot,
                (schedule,),
            )

    def test_fuel_does_not_scale_by_vessels_required(self) -> None:
        schedule = self.schedules[0]

        one_vessel = calculate_fuel_consumption(
            self.snapshot,
            (replace(schedule, vessels_required=1),),
        )

        many_vessels = calculate_fuel_consumption(
            self.snapshot,
            (replace(schedule, vessels_required=99),),
        )

        self.assertEqual(
            one_vessel.total_annual_fuel_tons,
            many_vessels.total_annual_fuel_tons,
        )

    # =========================================================
    # CO2 CONVERSION TESTS
    # =========================================================

    def test_existing_fuel_and_ton_to_kilogram_conversions_are_used(self) -> None:
        fuel_tons = FuelTons(2.0)

        co2_tons = fuel_to_co2_tons(fuel_tons)
        co2_kg = co2_tons_to_kg(co2_tons)

        fuel_report = FuelConsumptionReport(
            route_results=(),
            operating_weeks_per_year=WEEKS_PER_YEAR,
            total_weekly_fuel_tons=FuelTons(0),
            total_annual_fuel_tons=fuel_tons,
        )

        result = calculate_environmental_performance(
            self.snapshot,
            fuel_report,
            self.cargo,
        )

        self.assertAlmostEqual(
            co2_tons,
            2 * CO2_TONS_PER_FUEL_TON,
        )

        self.assertAlmostEqual(
            co2_kg,
            2 * CO2_TONS_PER_FUEL_TON * 1000,
        )

        self.assertAlmostEqual(
            result.annual_co2_tons,
            6.228,
        )

        self.assertAlmostEqual(
            result.annual_co2_kg,
            6228,
        )

    # =========================================================
    # OD-BASED AND NETWORK-BASED TRANSPORT WORK
    # =========================================================

    def test_transport_work_uses_direct_od_distance_not_path_distance(self) -> None:
        route_fuel = calculate_fuel_consumption(
            self.snapshot,
            self.schedules,
        )

        result = calculate_environmental_performance(
            self.snapshot,
            route_fuel,
            self.cargo,
        )

        expected_od_work = 0.0
        expected_network_work = 0.0
        path_distance_differs = False

        for allocation in self.cargo.od_allocations:

            direct_distance_nm = (
                self.snapshot.distance_matrix.distance_nm(
                    allocation.origin,
                    allocation.destination,
                )
            )

            direct_distance_km = (
                self.snapshot.distance_matrix.distance_km(
                    allocation.origin,
                    allocation.destination,
                )
            )

            expected_od_work += (
                allocation.allocated_demand_teu_per_week
                * WEEKS_PER_YEAR
                * direct_distance_km
            )

            for flow in allocation.path_flows:

                path_distance_nm = float(
                    flow.path.distance_nm
                )

                path_distance_differs = (
                    path_distance_differs
                    or not math.isclose(
                        path_distance_nm,
                        float(direct_distance_nm),
                        rel_tol=0.0,
                        abs_tol=1e-9,
                    )
                )

                expected_network_work += (
                    flow.allocated_teu_per_week
                    * WEEKS_PER_YEAR
                    * path_distance_nm
                    * KM_PER_NM
                )

        self.assertTrue(
            path_distance_differs,
            "Test data should contain at least one actual path "
            "whose distance differs from direct OD distance.",
        )

        self.assertAlmostEqual(
            result.annual_transport_work_teu_km,
            expected_od_work,
        )

        self.assertAlmostEqual(
            result.annual_network_transport_work_teu_km,
            expected_network_work,
        )

        self.assertAlmostEqual(
            result.co2_intensity_kg_per_teu_km,
            result.annual_co2_kg / expected_od_work,
        )

        self.assertAlmostEqual(
            result.network_co2_intensity_kg_per_teu_km,
            result.annual_co2_kg / expected_network_work,
        )

        self.assertIs(
            result.co2_intensity_status,
            EnvironmentalMetricStatus.DEFINED,
        )

        self.assertIs(
            result.network_co2_intensity_status,
            EnvironmentalMetricStatus.DEFINED,
        )

    def test_network_transport_work_uses_allocated_path_flows(self) -> None:
        route_fuel = calculate_fuel_consumption(
            self.snapshot,
            self.schedules,
        )

        result = calculate_environmental_performance(
            self.snapshot,
            route_fuel,
            self.cargo,
        )

        expected_work = sum(
            float(flow.allocated_teu_per_week)
            * WEEKS_PER_YEAR
            * float(flow.path.distance_nm)
            * KM_PER_NM
            for allocation in self.cargo.od_allocations
            for flow in allocation.path_flows
        )

        self.assertAlmostEqual(
            result.annual_network_transport_work_teu_km,
            expected_work,
        )

        self.assertGreater(
            result.annual_network_transport_work_teu_km,
            0,
        )

    def test_zero_transport_work_marks_both_intensities_not_applicable(self) -> None:
        fuel = calculate_fuel_consumption(
            self.snapshot,
            self.schedules,
        )

        no_cargo = replace(
            self.cargo,
            od_allocations=(),
        )

        result = calculate_environmental_performance(
            self.snapshot,
            fuel,
            no_cargo,
        )

        # OD-based metrics
        self.assertEqual(
            result.annual_transport_work_teu_km,
            0,
        )

        self.assertIsNone(
            result.co2_intensity_kg_per_teu_km,
        )

        self.assertIs(
            result.co2_intensity_status,
            EnvironmentalMetricStatus.NOT_APPLICABLE_ZERO_TRANSPORT_WORK,
        )

        # Network-based metrics
        self.assertEqual(
            result.annual_network_transport_work_teu_km,
            0,
        )

        self.assertIsNone(
            result.network_co2_intensity_kg_per_teu_km,
        )

        self.assertIs(
            result.network_co2_intensity_status,
            EnvironmentalMetricStatus.NOT_APPLICABLE_ZERO_TRANSPORT_WORK,
        )

    # =========================================================
    # INDEPENDENT FUEL BENCHMARK TESTS
    # =========================================================

    def test_r1_fuel_matches_independent_reference(self) -> None:
        r1_route = next(
            route
            for route in self.routes
            if route.route_code == "R1"
        )

        r1_schedule = next(
            schedule
            for schedule in self.schedules
            if schedule.route_code == "R1"
        )

        fuel = calculate_fuel_consumption(
            self.snapshot,
            (r1_schedule,),
        )

        result = fuel.route_results[0]

        independent = compute_r1_reference(
            {
                (origin, destination):
                    self.snapshot.distance_matrix.distance_nm(
                        origin,
                        destination,
                    )
                for origin in self.snapshot.distance_matrix.port_codes
                for destination in self.snapshot.distance_matrix.port_codes
            },
            {
                record.port_code: float(record.hours_per_call)
                for record in self.snapshot.port_handling_times
                if record.vessel_type == "L"
                and record.hours_per_call is not None
            },
            float(self._specification("L", 14).sea_fuel_ton_per_day),
            float(self._specification("L", 14).berth_fuel_ton_per_day),
        )

        self.assertEqual(
            r1_route.route_code,
            "R1",
        )

        self.assertAlmostEqual(
            independent["fuel_per_round_trip_tons"],
            244.616,
            delta=0.001,
        )

        self.assertAlmostEqual(
            result.fuel_tons_per_round_trip,
            independent["fuel_per_round_trip_tons"],
            places=9,
        )

    def test_r7_fuel_matches_independent_reference(self) -> None:
        r7_schedule = next(
            schedule
            for schedule in self.schedules
            if schedule.route_code == "R7"
        )

        specification = self._specification("M", 12)

        expected_sailing_hours = 330.8333333333333
        expected_handling_hours = 220.0
        expected_sea_rate = 6.0
        expected_berth_rate = 2.2

        self.assertAlmostEqual(
            r7_schedule.round_trip_sailing_hours,
            expected_sailing_hours,
            places=6,
        )

        self.assertAlmostEqual(
            r7_schedule.round_trip_handling_hours,
            expected_handling_hours,
            places=6,
        )

        self.assertAlmostEqual(
            float(specification.sea_fuel_ton_per_day),
            expected_sea_rate,
            places=6,
        )

        self.assertAlmostEqual(
            float(specification.berth_fuel_ton_per_day),
            expected_berth_rate,
            places=6,
        )

        expected_sea_fuel = (
            expected_sailing_hours / 24 * expected_sea_rate
        )

        expected_berth_fuel = (
            expected_handling_hours / 24 * expected_berth_rate
        )

        expected_total = (
            expected_sea_fuel + expected_berth_fuel
        )

        report = calculate_fuel_consumption(
            self.snapshot,
            (r7_schedule,),
        )

        result = report.route_results[0]

        self.assertAlmostEqual(
            result.sea_fuel_tons_per_round_trip,
            expected_sea_fuel,
            places=6,
        )

        self.assertAlmostEqual(
            result.berth_fuel_tons_per_round_trip,
            expected_berth_fuel,
            places=6,
        )

        self.assertAlmostEqual(
            result.fuel_tons_per_round_trip,
            expected_total,
            places=6,
        )

        self.assertAlmostEqual(
            result.fuel_tons_per_round_trip,
            102.875,
            places=6,
        )

    def test_baseline_r1_r7_annual_fuel_is_reproducible(self) -> None:
        r1_schedule = next(
            schedule
            for schedule in self.schedules
            if schedule.route_code == "R1"
        )

        r7_schedule = next(
            schedule
            for schedule in self.schedules
            if schedule.route_code == "R7"
        )

        report = calculate_fuel_consumption(
            self.snapshot,
            (r1_schedule, r7_schedule),
        )

        results = {
            result.route_code: result
            for result in report.route_results
        }

        self.assertAlmostEqual(
            results["R1"].fuel_tons_per_round_trip,
            244.6160714285714,
            places=6,
        )

        self.assertAlmostEqual(
            results["R7"].fuel_tons_per_round_trip,
            102.875,
            places=6,
        )

        self.assertAlmostEqual(
            results["R1"].annual_fuel_tons,
            12720.0357142857,
            places=6,
        )

        self.assertAlmostEqual(
            results["R7"].annual_fuel_tons,
            5349.5,
            places=6,
        )

        self.assertAlmostEqual(
            report.total_annual_fuel_tons,
            18069.5357142857,
            places=6,
        )

    def test_baseline_fuel_benchmark_discrepancy_is_preserved(self) -> None:
        report = calculate_fuel_consumption(
            self.snapshot,
            self.schedules,
        )

        # Static annual fuel benchmark from financial_data.xlsx.
        benchmark_fuel_tons = 18068.0

        calculated_fuel_tons = float(
            report.total_annual_fuel_tons
        )

        discrepancy = (
            calculated_fuel_tons - benchmark_fuel_tons
        )

        self.assertAlmostEqual(
            calculated_fuel_tons,
            18069.5357142857,
            places=6,
        )

        self.assertAlmostEqual(
            discrepancy,
            1.5357142857,
            places=6,
        )

        # The discrepancy is intentionally preserved.
        # Do not modify calculated fuel to force benchmark equality.
        self.assertGreater(
            abs(discrepancy),
            0.5,
        )


if __name__ == "__main__":
    unittest.main()
