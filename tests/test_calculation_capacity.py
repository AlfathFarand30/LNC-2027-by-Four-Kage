"""Tests for directed route-leg and transshipment-yard capacity accounting."""

from dataclasses import replace
from pathlib import Path
import unittest

from src.calculations.capacity import (
    CapacityConstraintError,
    calculate_capacity_report,
    validate_capacity_constraints,
)
from src.calculations.cargo_calculator import allocate_cargo
from src.calculations.models import (
    DemandRecord,
    DemandSourceStatus,
    RouteService,
    ServiceLeg,
    TariffRecord,
    TariffStatus,
)
from src.calculations.units import NauticalMiles, RupiahMillion, TEU
from src.data.processed_loader import load_processed_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def service(
    service_id: str,
    waypoints: tuple[str, ...],
    capacity: float = 100,
    frequency: int = 1,
    distances: tuple[float, ...] | None = None,
) -> RouteService:
    segment_distances = distances or tuple(10.0 for _ in range(len(waypoints) - 1))
    legs = tuple(
        ServiceLeg(
            service_id=service_id,
            route_code=service_id,
            sequence_number=index,
            origin=waypoints[index - 1],
            destination=waypoints[index],
            distance_nm=NauticalMiles(segment_distances[index - 1]),
            nominal_capacity_teu=TEU(capacity),
            frequency_round_trips_per_week=frequency,
        )
        for index in range(1, len(waypoints))
    )
    return RouteService(
        service_id=service_id,
        route_code=service_id,
        vessel_type="S",
        capacity_teu=TEU(capacity),
        frequency_round_trips_per_week=frequency,
        legs=legs,
    )


def demand(origin: str, destination: str, amount: float) -> DemandRecord:
    return DemandRecord(
        origin,
        destination,
        TEU(amount),
        DemandSourceStatus.NUMERIC_SOURCE,
    )


def tariff(origin: str, destination: str) -> TariffRecord:
    return TariffRecord(origin, destination, RupiahMillion(100), TariffStatus.DEFINED)


class CapacityCalculationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.snapshot = load_processed_data(PROJECT_ROOT / "data" / "processed")

    def allocate(self, demands, services):
        tariffs = tuple(tariff(record.origin, record.destination) for record in demands)
        return allocate_cargo(
            demands,
            tariffs,
            services,
            self.snapshot.ports,
            transshipment_surcharge_million_idr_per_teu=0.5,
            max_slot_utilization_fraction=0.95,
        )

    def test_exact_95_percent_limit_is_allowed(self) -> None:
        cargo = self.allocate(
            (demand("TKU", "TSM", 95),),
            (service("S1", ("TKU", "TSM")),),
        )
        report = calculate_capacity_report(cargo)
        leg = report.directed_leg_loads[0]
        self.assertAlmostEqual(leg.load_teu_per_week, 95)
        self.assertAlmostEqual(leg.nominal_capacity_teu_per_week, 100)
        self.assertAlmostEqual(leg.allowable_capacity_teu_per_week, 95)
        self.assertAlmostEqual(leg.utilization_of_nominal_capacity, 0.95)
        self.assertTrue(report.within_capacity)

    def test_excess_load_is_reported_and_validation_fails(self) -> None:
        cargo = self.allocate(
            (demand("TKU", "TSM", 100),),
            (service("S1", ("TKU", "TSM")),),
        )
        result = cargo.od_allocations[0]
        over_limit_flow = replace(result.path_flows[0], allocated_teu_per_week=TEU(96))
        over_limit_od = replace(
            result,
            original_demand_teu_per_week=TEU(96),
            allocated_demand_teu_per_week=TEU(96),
            unserved_demand_teu_per_week=TEU(0),
            path_flows=(over_limit_flow,),
        )
        over_limit_cargo = replace(
            cargo,
            od_allocations=(over_limit_od,),
            total_demand_teu_per_week=TEU(96),
            total_allocated_teu_per_week=TEU(96),
            total_unserved_teu_per_week=TEU(0),
        )
        report = calculate_capacity_report(over_limit_cargo)
        self.assertFalse(report.within_capacity)
        self.assertTrue(report.over_capacity_directed_legs)
        with self.assertRaises(CapacityConstraintError):
            validate_capacity_constraints(report)

    def test_multiple_od_flows_aggregate_on_shared_directed_legs(self) -> None:
        cargo = self.allocate(
            (
                demand("TKU", "BNR", 20),
                demand("TKU", "KRT", 15),
            ),
            (service("CHAIN", ("TKU", "TSM", "BNR", "KRT")),),
        )
        report = calculate_capacity_report(cargo)
        loads = {(item.origin, item.destination): item for item in report.directed_leg_loads}
        self.assertEqual(loads[("TKU", "TSM")].load_teu_per_week, 35)
        self.assertEqual(loads[("TSM", "BNR")].load_teu_per_week, 35)
        self.assertEqual(loads[("BNR", "KRT")].load_teu_per_week, 15)
        self.assertEqual(report.total_allocated_teu_per_week, 35)

    def test_outbound_and_return_direction_loads_are_distinct(self) -> None:
        cargo = self.allocate(
            (
                demand("TKU", "TSM", 20),
                demand("TSM", "TKU", 30),
            ),
            (service("PENDULUM", ("TKU", "TSM", "TKU")),),
        )
        report = calculate_capacity_report(cargo)
        loads = {(item.origin, item.destination): item.load_teu_per_week for item in report.directed_leg_loads}
        self.assertEqual(loads[("TKU", "TSM")], 20)
        self.assertEqual(loads[("TSM", "TKU")], 30)

    def test_capacity_from_multiple_services_is_aggregated_once_per_service(self) -> None:
        cargo = self.allocate(
            (demand("TKU", "TSM", 150),),
            (
                service("S1", ("TKU", "TSM"), capacity=100),
                service("S2", ("TKU", "TSM"), capacity=100),
            ),
        )
        report = calculate_capacity_report(cargo)
        leg = report.directed_leg_loads[0]
        self.assertEqual(leg.load_teu_per_week, 150)
        self.assertEqual(leg.nominal_capacity_teu_per_week, 200)
        self.assertEqual(leg.allowable_capacity_teu_per_week, 190)
        self.assertEqual(set(leg.service_ids), {"S1", "S2"})
        self.assertTrue(leg.within_allowable_capacity)

    def test_distance_weighted_network_utilization(self) -> None:
        cargo = self.allocate(
            (demand("TKU", "BNR", 50),),
            (
                service(
                    "LONG",
                    ("TKU", "TSM", "BNR"),
                    capacity=100,
                    distances=(10, 20),
                ),
            ),
        )
        report = calculate_capacity_report(cargo)
        self.assertAlmostEqual(report.distance_weighted_load_teu_nm_per_week, 1500)
        self.assertAlmostEqual(
            report.distance_weighted_nominal_capacity_teu_nm_per_week, 3000
        )
        self.assertAlmostEqual(report.network_slot_utilization, 0.5)

    def test_transfer_yard_load_is_counted_per_transfer_event(self) -> None:
        services = (
            service("S1", ("TKU", "TSM"), capacity=250),
            service("S2", ("TSM", "PGD"), capacity=250),
        )
        cargo = self.allocate((demand("TKU", "PGD", 200),), services)
        report = calculate_capacity_report(cargo)
        tsm = next(item for item in report.transfer_yard_loads if item.port_code == "TSM")
        self.assertEqual(tsm.transferred_teu_per_week, 110)
        self.assertEqual(tsm.capacity_teu_per_week, 110)
        self.assertTrue(tsm.within_capacity)


if __name__ == "__main__":
    unittest.main()
