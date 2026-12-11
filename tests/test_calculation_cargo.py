"""Synthetic and source-backed tests for cargo path finding and allocation."""

from dataclasses import replace
from pathlib import Path
import unittest

from src.calculations.cargo_calculator import (
    CargoCalculationError,
    allocate_cargo,
    build_route_services,
    validate_cargo_allocation,
)
from src.calculations.models import (
    AllocationNetworkScope,
    CargoAllocationReason,
    CargoAllocationPolicy,
    CargoAllocationStatus,
    DemandRecord,
    DemandSourceStatus,
    RouteService,
    ServiceLeg,
    TariffRecord,
    TariffStatus,
    TransshipmentSurchargeBasis,
)
from src.calculations.route_calculator import calculate_candidate_routes
from src.calculations.schedule import calculate_snapshot_schedule
from src.calculations.units import NauticalMiles, RupiahMillion, TEU
from src.data.processed_loader import load_processed_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def make_service(
    service_id: str,
    waypoints: tuple[str, ...],
    capacity_teu: float = 100,
    frequency: int = 1,
    distances_nm: tuple[float, ...] | None = None,
) -> RouteService:
    distances = distances_nm or tuple(10.0 for _ in range(len(waypoints) - 1))
    legs = tuple(
        ServiceLeg(
            service_id=service_id,
            route_code=service_id,
            sequence_number=index,
            origin=waypoints[index - 1],
            destination=waypoints[index],
            distance_nm=NauticalMiles(distances[index - 1]),
            nominal_capacity_teu=TEU(capacity_teu),
            frequency_round_trips_per_week=frequency,
        )
        for index in range(1, len(waypoints))
    )
    return RouteService(
        service_id=service_id,
        route_code=service_id,
        vessel_type="S",
        capacity_teu=TEU(capacity_teu),
        frequency_round_trips_per_week=frequency,
        legs=legs,
    )


def make_demand(origin: str, destination: str, amount: float) -> DemandRecord:
    return DemandRecord(
        origin,
        destination,
        TEU(amount),
        DemandSourceStatus.NUMERIC_SOURCE,
    )


def make_tariff(origin: str, destination: str, amount: float = 100) -> TariffRecord:
    return TariffRecord(
        origin,
        destination,
        RupiahMillion(amount),
        TariffStatus.DEFINED,
    )


class CargoCalculationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.snapshot = load_processed_data(PROJECT_ROOT / "data" / "processed")
        cls.routes = calculate_candidate_routes(cls.snapshot)
        cls.routes_by_code = {route.route_code: route for route in cls.routes}
        cls.ports = cls.snapshot.ports

    def services_for(self, *route_codes: str) -> tuple[RouteService, ...]:
        routes = tuple(self.routes_by_code[code] for code in route_codes)
        schedules = tuple(
            calculate_snapshot_schedule(route, self.snapshot, "M", 12, 1)
            for route in routes
        )
        return build_route_services(self.snapshot, routes, schedules)

    def allocate(
        self,
        demands: tuple[DemandRecord, ...],
        tariffs: tuple[TariffRecord, ...],
        services: tuple[RouteService, ...],
        ports=None,
        policy: CargoAllocationPolicy | None = None,
        network_scope: AllocationNetworkScope = AllocationNetworkScope.CUSTOM,
    ):
        return allocate_cargo(
            demands,
            tariffs,
            services,
            self.ports if ports is None else ports,
            0.5,
            0.95,
            policy,
            network_scope,
        )

    def test_direct_service_path(self) -> None:
        result = self.allocate(
            (make_demand("TKU", "TSM", 20),),
            (make_tariff("TKU", "TSM"),),
            self.services_for("R2"),
        )
        od = result.od_allocations[0]
        self.assertEqual(od.selected_path, ("TKU", "TSM"))
        self.assertEqual(od.allocated_demand_teu_per_week, 20)
        self.assertEqual(od.path_flows[0].path.transshipment_events, 0)
        self.assertEqual(od.path_flows[0].path.handling_moves, 2)
        self.assertEqual(od.reason_codes, ())

    def test_indirect_path_uses_one_permitted_transshipment(self) -> None:
        result = self.allocate(
            (make_demand("TKU", "PGD", 20),),
            (make_tariff("TKU", "PGD"),),
            self.services_for("R2", "R3"),
        )
        od = result.od_allocations[0]
        self.assertEqual(od.selected_path, ("TKU", "TSM", "PGD"))
        self.assertEqual(od.path_flows[0].path.transshipment_ports, ("TSM",))
        self.assertEqual(od.path_flows[0].path.handling_moves, 4)

    def test_no_service_path_leaves_demand_unserved(self) -> None:
        result = self.allocate(
            (make_demand("TRB", "TKU", 12),),
            (make_tariff("TRB", "TKU"),),
            self.services_for("R3"),
        )
        od = result.od_allocations[0]
        self.assertEqual(od.status, CargoAllocationStatus.UNSERVED_NO_PATH)
        self.assertEqual(od.reason_codes, (CargoAllocationReason.NO_ACTIVE_PATH,))
        self.assertEqual(od.unserved_demand_teu_per_week, 12)

    def test_zero_demand_is_not_routed(self) -> None:
        result = self.allocate(
            (make_demand("TKU", "TSM", 0),),
            (make_tariff("TKU", "TSM"),),
            self.services_for("R2"),
        )
        od = result.od_allocations[0]
        self.assertEqual(od.status, CargoAllocationStatus.ZERO_DEMAND)
        self.assertEqual(od.reason_codes, ())
        self.assertFalse(od.path_flows)
        self.assertEqual(result.total_allocated_teu_per_week, 0)

    def test_demand_is_partially_served_at_the_95_percent_slot_limit(self) -> None:
        result = self.allocate(
            (make_demand("TKU", "TSM", 300),),
            (make_tariff("TKU", "TSM"),),
            self.services_for("R2"),
        )
        od = result.od_allocations[0]
        self.assertEqual(od.allocated_demand_teu_per_week, 237.5)
        self.assertEqual(od.unserved_demand_teu_per_week, 62.5)
        self.assertEqual(od.status, CargoAllocationStatus.PARTIALLY_SERVED_CAPACITY)
        self.assertEqual(
            od.reason_codes, (CargoAllocationReason.VESSEL_CAPACITY_LIMIT,)
        )

    def test_nonpositive_margin_and_undefined_tariff_have_distinct_reasons(self) -> None:
        negative_margin = self.allocate(
            (make_demand("TKU", "TSM", 10),),
            (make_tariff("TKU", "TSM", 0),),
            self.services_for("R2"),
        ).od_allocations[0]
        self.assertEqual(
            negative_margin.status,
            CargoAllocationStatus.UNSERVED_NONPOSITIVE_MARGIN,
        )
        self.assertEqual(
            negative_margin.reason_codes,
            (CargoAllocationReason.NONPOSITIVE_MARGIN,),
        )

        undefined = TariffRecord("TKU", "TSM", None, TariffStatus.UNDEFINED)
        undefined_tariff = self.allocate(
            (make_demand("TKU", "TSM", 10),),
            (undefined,),
            self.services_for("R2"),
        ).od_allocations[0]
        self.assertEqual(undefined_tariff.status, CargoAllocationStatus.UNDEFINED_TARIFF)
        self.assertEqual(
            undefined_tariff.reason_codes,
            (CargoAllocationReason.TARIFF_UNDEFINED,),
        )

    def test_partial_margin_alternative_and_capacity_is_classified_as_mixed(self) -> None:
        services = (
            make_service("DIRECT", ("TKU", "BNR"), capacity_teu=10),
            make_service("FIRST", ("TKU", "TSM"), capacity_teu=10),
            make_service("SECOND", ("TSM", "BNR"), capacity_teu=10),
        )
        ports_by_code = {port.port_code: port for port in self.ports}
        endpoint_cost = float(
            ports_by_code["TKU"].handling_cost_million_idr_per_teu_per_move
            + ports_by_code["BNR"].handling_cost_million_idr_per_teu_per_move
        )
        direct_margin = 3 - endpoint_cost
        transfer_margin = (
            direct_margin
            - 2 * ports_by_code["TSM"].handling_cost_million_idr_per_teu_per_move
            - 0.5
        )
        self.assertGreater(direct_margin, 0)
        self.assertLessEqual(transfer_margin, 0)

        result = self.allocate(
            (make_demand("TKU", "BNR", 15),),
            (make_tariff("TKU", "BNR", 3),),
            services,
        )
        od = result.od_allocations[0]
        self.assertEqual(od.allocated_demand_teu_per_week, 9.5)
        self.assertEqual(od.unserved_demand_teu_per_week, 5.5)
        self.assertAlmostEqual(
            od.path_flows[0].path.margin_million_idr_per_teu, direct_margin
        )
        self.assertEqual(od.status, CargoAllocationStatus.PARTIALLY_SERVED_MIXED)
        self.assertEqual(
            set(od.reason_codes),
            {
                CargoAllocationReason.VESSEL_CAPACITY_LIMIT,
                CargoAllocationReason.NONPOSITIVE_MARGIN,
            },
        )

    def test_network_scope_is_explicit_and_trb_is_reachable_in_candidate_network(self) -> None:
        demand = (make_demand("TRB", "BNR", 10),)
        tariff = (make_tariff("TRB", "BNR"),)
        baseline = self.allocate(
            demand,
            tariff,
            self.services_for("R1", "R7"),
            network_scope=AllocationNetworkScope.BASELINE,
        )
        self.assertEqual(
            baseline.od_allocations[0].status,
            CargoAllocationStatus.UNSERVED_NO_PATH,
        )
        self.assertEqual(baseline.network_scope, AllocationNetworkScope.BASELINE)
        self.assertEqual(baseline.active_route_codes, ("R1", "R7"))

        candidate = self.allocate(
            demand,
            tariff,
            self.services_for("R4"),
            network_scope=AllocationNetworkScope.CANDIDATE,
        )
        self.assertEqual(
            candidate.od_allocations[0].status, CargoAllocationStatus.FULLY_SERVED
        )
        self.assertEqual(candidate.network_scope, AllocationNetworkScope.CANDIDATE)
        self.assertEqual(candidate.active_service_ids, ("R4",))

    def test_scope_validation_rejects_nonbaseline_routes(self) -> None:
        with self.assertRaisesRegex(CargoCalculationError, "BASELINE scope"):
            self.allocate(
                (make_demand("TKU", "TSM", 1),),
                (make_tariff("TKU", "TSM"),),
                self.services_for("R2"),
                network_scope=AllocationNetworkScope.BASELINE,
            )

    def test_equal_margin_paths_prefer_shorter_distance(self) -> None:
        result = self.allocate(
            (make_demand("TKU", "TSM", 5),),
            (make_tariff("TKU", "TSM"),),
            (
                make_service("LONG", ("TKU", "TSM"), distances_nm=(100,)),
                make_service("SHORT", ("TKU", "TSM"), distances_nm=(20,)),
            ),
        )
        self.assertEqual(
            result.od_allocations[0].path_flows[0].path.route_codes, ("SHORT",)
        )

    def test_greedy_margin_per_teu_is_not_a_global_margin_maximizer(self) -> None:
        service = make_service(
            "CHAIN", ("TKU", "TSM", "BNR"), capacity_teu=1
        )
        ports_by_code = {port.port_code: port for port in self.ports}

        def endpoint_cost(origin: str, destination: str) -> float:
            return float(
                ports_by_code[origin].handling_cost_million_idr_per_teu_per_move
                + ports_by_code[destination].handling_cost_million_idr_per_teu_per_move
            )
        demands = (
            make_demand("TKU", "BNR", 1),
            make_demand("TKU", "TSM", 1),
            make_demand("TSM", "BNR", 1),
        )
        tariffs = (
            make_tariff("TKU", "BNR", endpoint_cost("TKU", "BNR") + 10),
            make_tariff("TKU", "TSM", endpoint_cost("TKU", "TSM") + 9),
            make_tariff("TSM", "BNR", endpoint_cost("TSM", "BNR") + 9),
        )
        result = self.allocate(demands, tariffs, (service,))
        self.assertEqual(
            result.allocation_method.value, "greedy_margin_per_teu"
        )
        greedy_margin = sum(
            float(flow.allocated_teu_per_week)
            * float(flow.path.margin_million_idr_per_teu)
            for od in result.od_allocations
            for flow in od.path_flows
        )
        feasible_alternative_margin = 0.95 * 9 + 0.95 * 9
        self.assertAlmostEqual(greedy_margin, 9.5)
        self.assertGreater(feasible_alternative_margin, greedy_margin)

    def test_disabled_transfer_port_cannot_connect_services(self) -> None:
        ports = tuple(
            replace(port, transshipment_allowed=False)
            if port.port_code == "TSM"
            else port
            for port in self.ports
        )
        result = self.allocate(
            (make_demand("TKU", "PGD", 20),),
            (make_tariff("TKU", "PGD"),),
            self.services_for("R2", "R3"),
            ports=ports,
        )
        self.assertEqual(
            result.od_allocations[0].status,
            CargoAllocationStatus.UNSERVED_ROUTE_CONSTRAINT,
        )
        self.assertEqual(
            result.od_allocations[0].reason_codes,
            (CargoAllocationReason.ROUTE_CONSTRAINT,),
        )

    def test_surcharge_basis_is_configurable_for_multiple_transfers(self) -> None:
        services = (
            make_service("S1", ("TKU", "TSM")),
            make_service("S2", ("TSM", "BNR")),
            make_service("S3", ("BNR", "KRT")),
        )
        demand = (make_demand("TKU", "KRT", 5),)
        tariff = (make_tariff("TKU", "KRT", 100),)
        per_shipment = self.allocate(demand, tariff, services)
        per_event = self.allocate(
            demand,
            tariff,
            services,
            policy=CargoAllocationPolicy(
                transshipment_surcharge_basis=TransshipmentSurchargeBasis.PER_EVENT
            ),
        )
        shipment_path = per_shipment.od_allocations[0].path_flows[0].path
        event_path = per_event.od_allocations[0].path_flows[0].path
        self.assertEqual(shipment_path.transshipment_events, 2)
        self.assertEqual(shipment_path.transshipment_surcharge_million_idr_per_teu, 0.5)
        self.assertEqual(event_path.transshipment_surcharge_million_idr_per_teu, 1.0)
        self.assertEqual(per_shipment.transshipment_surcharge_basis, TransshipmentSurchargeBasis.PER_SHIPMENT)

    def test_flow_conservation_and_served_demand_are_not_double_counted(self) -> None:
        result = self.allocate(
            (
                make_demand("TKU", "TSM", 20),
                make_demand("TKU", "BNR", 30),
            ),
            (
                make_tariff("TKU", "TSM"),
                make_tariff("TKU", "BNR"),
            ),
            self.services_for("R2"),
        )
        validate_cargo_allocation(result)
        self.assertEqual(result.total_demand_teu_per_week, 50)
        self.assertEqual(result.total_allocated_teu_per_week, 50)
        self.assertEqual(
            sum(row.allocated_demand_teu_per_week for row in result.od_allocations),
            result.total_allocated_teu_per_week,
        )

    def test_source_transfer_yard_limit_is_applied(self) -> None:
        services = (
            make_service("S1", ("TKU", "TSM"), 100),
            make_service("S2", ("TSM", "PGD"), 100),
        )
        ports = tuple(
            replace(port, transshipment_capacity_teu_per_week=TEU(25))
            if port.port_code == "TSM"
            else port
            for port in self.ports
        )
        result = self.allocate(
            (make_demand("TKU", "PGD", 50),),
            (make_tariff("TKU", "PGD"),),
            services,
            ports=ports,
        )
        od = result.od_allocations[0]
        self.assertEqual(od.allocated_demand_teu_per_week, 25)
        self.assertEqual(od.unserved_demand_teu_per_week, 25)
        self.assertEqual(od.status, CargoAllocationStatus.PARTIALLY_SERVED_CAPACITY)
        self.assertEqual(
            od.reason_codes, (CargoAllocationReason.TRANSFER_YARD_LIMIT,)
        )
        self.assertEqual(od.path_flows[0].path.transshipment_ports, ("TSM",))

    def test_unserved_capacity_reports_the_exhausted_vessel_leg(self) -> None:
        service = make_service("CHAIN", ("TKU", "TSM", "BNR"), capacity_teu=10)
        result = self.allocate(
            (
                make_demand("TKU", "TSM", 9.5),
                make_demand("TKU", "BNR", 5),
            ),
            (
                make_tariff("TKU", "TSM", 100),
                make_tariff("TKU", "BNR", 50),
            ),
            (service,),
        )
        first, blocked = result.od_allocations
        self.assertEqual(first.allocated_demand_teu_per_week, 9.5)
        self.assertEqual(blocked.allocated_demand_teu_per_week, 0)
        self.assertEqual(blocked.unserved_demand_teu_per_week, 5)
        self.assertEqual(blocked.status, CargoAllocationStatus.UNSERVED_CAPACITY)
        self.assertEqual(
            blocked.reason_codes, (CargoAllocationReason.VESSEL_CAPACITY_LIMIT,)
        )

    def test_vessel_and_transfer_yard_limits_are_both_reported_as_mixed(self) -> None:
        services = (
            make_service("S1", ("TKU", "TSM"), 100),
            make_service("S2", ("TSM", "PGD"), 100),
        )
        ports = tuple(
            replace(port, transshipment_capacity_teu_per_week=TEU(95))
            if port.port_code == "TSM"
            else port
            for port in self.ports
        )
        result = self.allocate(
            (make_demand("TKU", "PGD", 120),),
            (make_tariff("TKU", "PGD"),),
            services,
            ports=ports,
        )
        od = result.od_allocations[0]
        self.assertEqual(od.allocated_demand_teu_per_week, 95)
        self.assertEqual(od.unserved_demand_teu_per_week, 25)
        self.assertEqual(od.status, CargoAllocationStatus.PARTIALLY_SERVED_MIXED)
        self.assertEqual(
            set(od.reason_codes),
            {
                CargoAllocationReason.VESSEL_CAPACITY_LIMIT,
                CargoAllocationReason.TRANSFER_YARD_LIMIT,
            },
        )


if __name__ == "__main__":
    unittest.main()
