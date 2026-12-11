"""Operational Calculation Engine tests: demand, routes, schedules, and fleet."""

from dataclasses import replace
from pathlib import Path
import unittest

from src.calculations.demand import (
    DemandCalculationError,
    calculate_demand,
    summarize_demand,
)
from src.calculations.models import (
    VesselInstanceAssignment,
    VesselOwnership,
    VesselRouteRequirement,
)
from src.calculations.route_calculator import (
    calculate_baseline_routes,
    calculate_candidate_routes,
)
from src.calculations.schedule import (
    ScheduleCalculationError,
    calculate_route_schedule,
    calculate_snapshot_schedule,
)
from src.calculations.vessel_calculator import (
    VesselAssignmentError,
    VesselCompatibilityError,
    calculate_fleet_plan,
    requirement_from_schedule,
    validate_route_vessel_compatibility,
    validate_vessel_assignments,
)
from src.data.processed_loader import load_processed_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class OperationalCalculationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.snapshot = load_processed_data(PROJECT_ROOT / "data" / "processed")
        cls.candidate_routes = calculate_candidate_routes(cls.snapshot)
        cls.baseline_routes = calculate_baseline_routes(cls.snapshot)
        cls.routes_by_code = {route.route_code: route for route in cls.candidate_routes}

    def test_demand_summary_retains_all_od_records_and_source_status(self) -> None:
        summary = calculate_demand(self.snapshot)
        self.assertEqual(len(summary.records), 81)
        self.assertEqual(summary.total_teu_per_week, 828)
        self.assertEqual(len(summary.by_origin), 9)
        self.assertEqual(len(summary.by_destination), 9)
        self.assertEqual(len(summary.zero_demand_pairs), 41)
        self.assertTrue(
            all(
                record.source_status.value == "no_demand_dash"
                for record in summary.zero_demand_pairs
            )
        )

    def test_duplicate_od_record_is_rejected(self) -> None:
        records = self.snapshot.demand_records
        with self.assertRaisesRegex(DemandCalculationError, "Duplicate demand record"):
            summarize_demand(records + (records[0],))

    def test_all_candidate_and_baseline_routes_are_expanded(self) -> None:
        self.assertEqual(len(self.candidate_routes), 8)
        self.assertEqual(len(self.baseline_routes), 2)
        self.assertEqual(
            tuple(route.route_code for route in self.baseline_routes), ("R1", "R7")
        )
        for route in self.candidate_routes + self.baseline_routes:
            self.assertTrue(route.outbound_legs)
            self.assertTrue(route.return_legs)
            self.assertAlmostEqual(
                route.round_trip_distance_nm,
                route.outbound_distance_nm + route.return_distance_nm,
            )

    def test_r1_directed_legs_distances_and_call_counts(self) -> None:
        route = self.routes_by_code["R1"]
        self.assertEqual(
            tuple((leg.origin, leg.destination) for leg in route.outbound_legs),
            (
                ("TKU", "TSM"),
                ("TSM", "BNR"),
                ("BNR", "KRT"),
                ("KRT", "TMT"),
                ("TMT", "SRD"),
            ),
        )
        self.assertEqual(
            tuple((leg.origin, leg.destination) for leg in route.return_legs),
            (
                ("SRD", "TMT"),
                ("TMT", "KRT"),
                ("KRT", "BNR"),
                ("BNR", "TSM"),
                ("TSM", "TKU"),
            ),
        )
        self.assertAlmostEqual(route.outbound_distance_nm, 2435)
        self.assertAlmostEqual(route.return_distance_nm, 2435)
        self.assertAlmostEqual(route.round_trip_distance_nm, 4870)
        self.assertEqual(
            {
                visit.port_code: visit.visits_per_round_trip
                for visit in route.port_visits
            },
            {"TKU": 1, "TSM": 2, "BNR": 2, "KRT": 2, "TMT": 2, "SRD": 1},
        )

    def test_baseline_return_sequence_comes_from_matching_candidate(self) -> None:
        baseline_by_code = {route.route_code: route for route in self.baseline_routes}
        candidate_by_code = self.routes_by_code
        for code in ("R1", "R7"):
            self.assertEqual(
                baseline_by_code[code].full_round_trip_sequence,
                candidate_by_code[code].full_round_trip_sequence,
            )

    def test_r1_schedule_matches_reference(self) -> None:
        route = self.routes_by_code["R1"]
        schedule = calculate_snapshot_schedule(
            route, self.snapshot, "L", 14, frequency_round_trips_per_week=1
        )
        self.assertAlmostEqual(schedule.outbound_sailing_hours, 2435 / 14)
        self.assertAlmostEqual(schedule.return_sailing_hours, 2435 / 14)
        self.assertAlmostEqual(schedule.round_trip_sailing_hours, 347.857142857, places=6)
        self.assertEqual(schedule.one_way_handling_hours, 166)
        self.assertEqual(schedule.return_handling_hours, 110)
        self.assertEqual(schedule.round_trip_handling_hours, 276)
        self.assertAlmostEqual(schedule.cycle_time_days, 25.994047619, places=6)
        self.assertEqual(schedule.vessels_required, 4)
        self.assertAlmostEqual(schedule.one_way_transit_days, 14.163690476, places=6)

    def test_frequency_increase_changes_fleet_requirement(self) -> None:
        route = self.routes_by_code["R1"]
        vessel = next(
            item
            for item in self.snapshot.vessel_specifications
            if item.vessel_type == "L" and item.speed_kn == 14
        )
        weekly = calculate_route_schedule(
            route, vessel, self.snapshot.port_handling_times, 1
        )
        twice_weekly = calculate_route_schedule(
            route, vessel, self.snapshot.port_handling_times, 2
        )
        self.assertEqual(weekly.vessels_required, 4)
        self.assertEqual(twice_weekly.vessels_required, 8)

    def test_invalid_frequency_and_prohibited_schedule_are_rejected(self) -> None:
        route = self.routes_by_code["R1"]
        vessel_l = next(
            item
            for item in self.snapshot.vessel_specifications
            if item.vessel_type == "L" and item.speed_kn == 14
        )
        with self.assertRaisesRegex(ScheduleCalculationError, "positive integer"):
            calculate_route_schedule(
                route, vessel_l, self.snapshot.port_handling_times, 0
            )
        with self.assertRaisesRegex(ScheduleCalculationError, "NOT_ALLOWED"):
            calculate_route_schedule(
                self.routes_by_code["R4"],
                vessel_l,
                self.snapshot.port_handling_times,
                1,
            )

    def test_vessel_route_compatibility_rules(self) -> None:
        validate_route_vessel_compatibility(
            self.routes_by_code["R1"], "L", self.snapshot.port_handling_times
        )
        validate_route_vessel_compatibility(
            self.routes_by_code["R4"], "S", self.snapshot.port_handling_times
        )
        validate_route_vessel_compatibility(
            self.routes_by_code["R8"], "M", self.snapshot.port_handling_times
        )
        for route_code in ("R4", "R8"):
            with self.subTest(route=route_code):
                with self.assertRaises(VesselCompatibilityError):
                    validate_route_vessel_compatibility(
                        self.routes_by_code[route_code],
                        "L",
                        self.snapshot.port_handling_times,
                    )

    def test_fleet_plan_compares_owned_activation_with_charter_cost(self) -> None:
        schedule = calculate_snapshot_schedule(
            self.routes_by_code["R1"], self.snapshot, "L", 14, 1
        )
        requirement = requirement_from_schedule(schedule)
        plan = calculate_fleet_plan(
            self.snapshot, self.candidate_routes, (requirement,)
        )
        allocation = next(item for item in plan.allocations if item.vessel_type == "L")
        self.assertEqual(allocation.owned_active, 2)
        self.assertEqual(allocation.chartered, 2)
        self.assertEqual(allocation.owned_laid_up, 0)
        self.assertLess(
            allocation.marginal_owned_activation_million_idr_per_day,
            allocation.charter_cost_million_idr_per_day,
        )
        self.assertEqual(len(plan.assignments), 4)
        self.assertEqual(len({item.vessel_id for item in plan.assignments}), 4)

    def test_cheaper_charter_can_be_selected_over_active_owned_vessel(self) -> None:
        fleet_costs = tuple(
            replace(cost, charter_cost_million_idr_per_day=10)
            if cost.vessel_type == "L"
            else cost
            for cost in self.snapshot.fleet_costs
        )
        snapshot = replace(self.snapshot, fleet_costs=fleet_costs)
        plan = calculate_fleet_plan(
            snapshot,
            self.candidate_routes,
            (VesselRouteRequirement("R1", "L", 1),),
        )
        allocation = next(item for item in plan.allocations if item.vessel_type == "L")
        self.assertEqual(allocation.owned_active, 0)
        self.assertEqual(allocation.chartered, 1)
        self.assertEqual(allocation.owned_laid_up, 2)

    def test_same_vessel_cannot_be_assigned_to_two_routes(self) -> None:
        duplicate_assignments = (
            VesselInstanceAssignment("L-owned-1", "L", VesselOwnership.OWNED, "R1"),
            VesselInstanceAssignment("L-owned-1", "L", VesselOwnership.OWNED, "R7"),
        )
        with self.assertRaisesRegex(VesselAssignmentError, "assigned more than once"):
            validate_vessel_assignments(
                duplicate_assignments,
                self.candidate_routes,
                self.snapshot,
            )

    def test_incompatible_or_unavailable_fleet_requirement_is_rejected(self) -> None:
        with self.assertRaisesRegex(VesselAssignmentError, "restricted to"):
            calculate_fleet_plan(
                self.snapshot,
                self.candidate_routes,
                (VesselRouteRequirement("R4", "L", 1),),
            )
        with self.assertRaisesRegex(VesselAssignmentError, "only 5 available"):
            calculate_fleet_plan(
                self.snapshot,
                self.candidate_routes,
                (VesselRouteRequirement("R4", "S", 6),),
            )


if __name__ == "__main__":
    unittest.main()
