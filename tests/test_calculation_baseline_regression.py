"""Regression checks against the official baseline performance workbook."""

from pathlib import Path
import unittest

from openpyxl import load_workbook

from src.calculations.capacity import calculate_capacity_report
from src.calculations.cargo_calculator import allocate_snapshot_cargo
from src.calculations.models import AllocationNetworkScope
from src.calculations.route_calculator import calculate_baseline_routes
from src.calculations.schedule import calculate_snapshot_schedule
from src.data.processed_loader import load_processed_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASELINE_WORKBOOK = PROJECT_ROOT / "data" / "raw" / "financial_data.xlsx"


class BaselineRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.snapshot = load_processed_data(PROJECT_ROOT / "data" / "processed")
        cls.routes = calculate_baseline_routes(cls.snapshot)
        configurations = {
            route.route_code: route for route in cls.snapshot.baseline_routes
        }
        cls.schedules = tuple(
            calculate_snapshot_schedule(
                route,
                cls.snapshot,
                configurations[route.route_code].vessel_type,
                configurations[route.route_code].speed_kn,
                configurations[route.route_code].frequency_round_trips_per_week,
            )
            for route in cls.routes
        )
        cls.cargo = allocate_snapshot_cargo(
            cls.snapshot,
            cls.routes,
            cls.schedules,
            network_scope=AllocationNetworkScope.BASELINE,
        )
        cls.capacity = calculate_capacity_report(cls.cargo)
        workbook = load_workbook(BASELINE_WORKBOOK, read_only=True, data_only=True)
        kpi_sheet = workbook["Baseline_KPI"]
        cls.kpis = {
            str(row[0]): row[1]
            for row in kpi_sheet.iter_rows(min_row=2, values_only=True)
        }
        port_sheet = workbook["Baseline_Port_Performance"]
        port_rows = tuple(port_sheet.iter_rows(values_only=True))
        cls.port_codes = tuple(str(code) for code in port_rows[0][1:])
        cls.port_fulfillment = dict(zip(cls.port_codes, port_rows[1][1:]))
        cls.port_calls = dict(zip(cls.port_codes, port_rows[2][1:]))
        workbook.close()

    def test_baseline_cargo_and_distance_weighted_slot_utilization(self) -> None:
        self.assertEqual(self.cargo.network_scope, AllocationNetworkScope.BASELINE)
        self.assertEqual(self.cargo.total_demand_teu_per_week, 828)
        self.assertEqual(self.cargo.total_allocated_teu_per_week, 714)
        self.assertEqual(self.cargo.total_unserved_teu_per_week, 114)
        self.assertEqual(
            self.cargo.total_demand_teu_per_week,
            self.cargo.total_allocated_teu_per_week
            + self.cargo.total_unserved_teu_per_week,
        )
        self.assertAlmostEqual(
            100 * self.cargo.total_allocated_teu_per_week
            / self.cargo.total_demand_teu_per_week,
            86.2,
            delta=0.05,
        )

        self.assertAlmostEqual(
            100 * self.capacity.network_slot_utilization,
            float(self.kpis["Utilisasi slot total"]),
            delta=0.05,
        )
        phase_legs: dict[str, set[tuple[str, int]]] = {
            "outbound": set(),
            "return": set(),
        }
        distances: dict[tuple[str, int], float] = {}
        for route in self.routes:
            for leg in route.outbound_legs:
                key = (route.route_code, leg.sequence_number)
                phase_legs["outbound"].add(key)
                distances[key] = float(leg.distance_nm)
            for leg in route.return_legs:
                key = (route.route_code, leg.sequence_number)
                phase_legs["return"].add(key)
                distances[key] = float(leg.distance_nm)

        for phase, indicator in (
            ("outbound", "Utilisasi slot arah pergi"),
            ("return", "Utilisasi slot arah balik"),
        ):
            rows = [
                row
                for row in self.capacity.service_leg_loads
                if (row.service_id, row.sequence_number) in phase_legs[phase]
            ]
            weighted_load = sum(
                float(row.load_teu_per_week)
                * distances[(row.service_id, row.sequence_number)]
                for row in rows
            )
            weighted_nominal_capacity = sum(
                float(row.nominal_capacity_teu_per_week)
                * distances[(row.service_id, row.sequence_number)]
                for row in rows
            )
            utilization_percent = 100 * weighted_load / weighted_nominal_capacity
            self.assertAlmostEqual(
                utilization_percent, float(self.kpis[indicator]), delta=0.05
            )

    def test_baseline_port_fulfillment_and_calls_match_official_workbook(self) -> None:
        demand_by_port = {code: 0.0 for code in self.port_codes}
        allocated_by_port = {code: 0.0 for code in self.port_codes}
        for allocation in self.cargo.od_allocations:
            demand = float(allocation.original_demand_teu_per_week)
            allocated = float(allocation.allocated_demand_teu_per_week)
            demand_by_port[allocation.origin] += demand
            demand_by_port[allocation.destination] += demand
            allocated_by_port[allocation.origin] += allocated
            allocated_by_port[allocation.destination] += allocated

        for port_code in self.port_codes:
            with self.subTest(port=port_code):
                fulfillment = (
                    100 * allocated_by_port[port_code] / demand_by_port[port_code]
                    if demand_by_port[port_code]
                    else 0.0
                )
                self.assertAlmostEqual(
                    fulfillment,
                    float(self.port_fulfillment[port_code]),
                    delta=0.5,
                )

        schedules = {schedule.route_code: schedule for schedule in self.schedules}
        calls_by_port = {code: 0 for code in self.port_codes}
        for route in self.routes:
            frequency = schedules[route.route_code].frequency_round_trips_per_week
            for visit in route.port_visits:
                calls_by_port[visit.port_code] += visit.visits_per_round_trip * frequency
        self.assertEqual(calls_by_port, self.port_calls)


if __name__ == "__main__":
    unittest.main()
