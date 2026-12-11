"""Financial calculation tests using independent synthetic inputs."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest

from src.calculations.cost_calculator import (
    FinancialCalculationError,
    calculate_annual_fleet_cost,
    calculate_annual_fuel_cost,
    calculate_annual_handling_cost,
    calculate_annual_port_call_cost,
    calculate_annual_revenue,
    calculate_financial_costs,
)
from src.calculations.cargo_calculator import allocate_snapshot_cargo
from src.calculations.fuel_calculator import calculate_fuel_consumption
from src.calculations.models import (
    AllocationNetworkScope,
    CalculationResult,
    CargoAllocationReport,
    CargoAllocationStatus,
    CargoPath,
    FleetCost,
    FleetPlan,
    FleetTypeAllocation,
    FuelConsumptionReport,
    ODCargoAllocation,
    ODPathFlow,
    PortInfo,
    PortVisitCount,
    RouteAnalysis,
    TariffRecord,
    TariffStatus,
    TransshipmentSurchargeBasis,
    VesselInstanceAssignment,
    VesselOwnership,
)
from src.calculations.route_calculator import calculate_baseline_routes
from src.calculations.schedule import calculate_snapshot_schedule
from src.calculations.units import FuelTons, NauticalMiles, RupiahMillion, TEU
from src.calculations.vessel_calculator import (
    calculate_fleet_plan,
    requirement_from_schedule,
)
from src.data.processed_loader import load_processed_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def make_path(
    handling_cost: float = 0.0, surcharge: float = 0.0
) -> CargoPath:
    return CargoPath(
        port_sequence=("A", "B"),
        route_codes=("R1",),
        service_legs=(),
        transshipment_ports=(),
        distance_nm=NauticalMiles(10),
        handling_moves=2,
        handling_cost_million_idr_per_teu=RupiahMillion(handling_cost),
        transshipment_surcharge_million_idr_per_teu=RupiahMillion(surcharge),
        margin_million_idr_per_teu=RupiahMillion(0),
    )


def make_od(
    origin: str,
    destination: str,
    flows: tuple[ODPathFlow, ...],
    demand: float,
) -> ODCargoAllocation:
    allocated = sum(float(flow.allocated_teu_per_week) for flow in flows)
    return ODCargoAllocation(
        origin=origin,
        destination=destination,
        original_demand_teu_per_week=TEU(demand),
        allocated_demand_teu_per_week=TEU(allocated),
        unserved_demand_teu_per_week=TEU(demand - allocated),
        path_flows=flows,
        status=(
            CargoAllocationStatus.FULLY_SERVED
            if demand == allocated
            else CargoAllocationStatus.PARTIALLY_SERVED_CAPACITY
        ),
    )


def make_cargo(*allocations: ODCargoAllocation) -> CargoAllocationReport:
    allocated = sum(
        float(flow.allocated_teu_per_week)
        for allocation in allocations
        for flow in allocation.path_flows
    )
    demand = sum(float(item.original_demand_teu_per_week) for item in allocations)
    return CargoAllocationReport(
        od_allocations=allocations,
        services=(),
        transfer_ports=(),
        total_demand_teu_per_week=TEU(demand),
        total_allocated_teu_per_week=TEU(allocated),
        total_unserved_teu_per_week=TEU(demand - allocated),
        max_slot_utilization_fraction=0.95,
        transshipment_surcharge_basis=TransshipmentSurchargeBasis.PER_SHIPMENT,
    )


def make_fleet_allocation(
    vessel_type: str,
    owned_active: int = 0,
    chartered: int = 0,
    owned_laid_up: int = 0,
) -> FleetTypeAllocation:
    return FleetTypeAllocation(
        vessel_type=vessel_type,
        vessels_required=owned_active + chartered,
        owned_available=owned_active + owned_laid_up,
        charter_available=chartered,
        owned_active=owned_active,
        chartered=chartered,
        owned_laid_up=owned_laid_up,
        marginal_owned_activation_million_idr_per_day=RupiahMillion(6.5),
        charter_cost_million_idr_per_day=RupiahMillion(20),
    )


def make_fleet_cost(
    vessel_type: str = "S",
    owned_daily: float = 10,
    charter_daily: float = 20,
    port_call: float = 5,
) -> FleetCost:
    return FleetCost(
        vessel_type=vessel_type,
        owned_fixed_cost_million_idr_per_day=RupiahMillion(owned_daily),
        charter_cost_million_idr_per_day=RupiahMillion(charter_daily),
        owned_fleet_count=3,
        maximum_charter_count=2,
        base_port_call_cost_million_idr=RupiahMillion(port_call),
    )


def make_route() -> RouteAnalysis:
    return RouteAnalysis(
        route_code="R1",
        route_name="Synthetic route",
        departure_order=("A", "B"),
        service_stop_sequence=("A", "B"),
        full_round_trip_sequence=("A", "B", "A"),
        outbound_legs=(),
        return_legs=(),
        outbound_distance_nm=NauticalMiles(10),
        return_distance_nm=NauticalMiles(10),
        round_trip_distance_nm=NauticalMiles(20),
        port_visits=(
            PortVisitCount("A", 1),
            PortVisitCount("B", 2),
        ),
    )


def make_port(port_code: str, cost_factor: float) -> PortInfo:
    return PortInfo(
        port_code=port_code,
        name=port_code,
        port_class="Synthetic",
        is_3tp=False,
        productivity_teu_per_hour=1,
        handling_cost_million_idr_per_teu_per_move=RupiahMillion(1),
        transshipment_allowed=True,
        transshipment_capacity_teu_per_week=TEU(100),
        transshipment_capacity_source_status="defined",
        port_call_cost_factor=cost_factor,
        minimum_calls_per_week=0,
    )


def synthetic_financial_inputs():
    cargo = make_cargo(
        make_od(
            "A",
            "B",
            (ODPathFlow(make_path(3, 0.5), TEU(2)),),
            demand=20,
        ),
        make_od(
            "C",
            "D",
            (ODPathFlow(make_path(4, 1.25), TEU(3)),),
            demand=30,
        ),
    )
    fleet = FleetPlan(
        allocations=(make_fleet_allocation("S", 2, 1, 1),),
        assignments=(),
    )
    fuel = FuelConsumptionReport(
        route_results=(),
        operating_weeks_per_year=52,
        total_weekly_fuel_tons=FuelTons(12.5 / 52),
        total_annual_fuel_tons=FuelTons(12.5),
    )
    return cargo, fleet, fuel


class FinancialCalculationTests(unittest.TestCase):
    def test_revenue_uses_allocated_cargo_and_actual_tariff_field(self) -> None:
        cargo = make_cargo(
            make_od(
                "A",
                "B",
                (ODPathFlow(make_path(), TEU(2)),),
                demand=99,
            ),
            make_od(
                "C",
                "D",
                (ODPathFlow(make_path(), TEU(3)),),
                demand=44,
            ),
        )
        tariffs = (
            TariffRecord("A", "B", RupiahMillion(10), TariffStatus.DEFINED),
            TariffRecord("C", "D", RupiahMillion(20), TariffStatus.DEFINED),
        )
        self.assertEqual(calculate_annual_revenue(cargo, tariffs), 4160)

    def test_allocated_cargo_with_undefined_or_missing_tariff_fails(self) -> None:
        cargo = make_cargo(
            make_od("A", "B", (ODPathFlow(make_path(), TEU(1)),), demand=1)
        )
        undefined = TariffRecord("A", "B", None, TariffStatus.UNDEFINED)
        with self.assertRaisesRegex(FinancialCalculationError, "UNDEFINED"):
            calculate_annual_revenue(cargo, (undefined,))
        with self.assertRaisesRegex(FinancialCalculationError, "Missing tariff"):
            calculate_annual_revenue(cargo, ())

    def test_owned_active_fleet_cost(self) -> None:
        actual = calculate_annual_fleet_cost(
            FleetPlan((make_fleet_allocation("S", owned_active=1),), ()),
            (make_fleet_cost(),),
        )
        self.assertEqual(actual, 3650)

    def test_chartered_fleet_cost(self) -> None:
        actual = calculate_annual_fleet_cost(
            FleetPlan((make_fleet_allocation("S", chartered=2),), ()),
            (make_fleet_cost(),),
        )
        self.assertEqual(actual, 14600)

    def test_laid_up_fleet_cost_uses_35_percent_default(self) -> None:
        actual = calculate_annual_fleet_cost(
            FleetPlan((make_fleet_allocation("S", owned_laid_up=3),), ()),
            (make_fleet_cost(),),
        )
        self.assertEqual(actual, 3832.5)

    def test_duplicate_assignments_do_not_inflate_aggregated_fleet_cost(self) -> None:
        assignment = VesselInstanceAssignment(
            "S-owned-1", "S", VesselOwnership.OWNED, "R1"
        )
        plan = FleetPlan(
            (make_fleet_allocation("S", owned_active=1),),
            (assignment, assignment),
        )
        self.assertEqual(calculate_annual_fleet_cost(plan, (make_fleet_cost(),)), 3650)

    def test_duplicate_fleet_allocation_is_rejected(self) -> None:
        plan = FleetPlan(
            (make_fleet_allocation("S", owned_active=1),) * 2,
            (),
        )
        with self.assertRaisesRegex(FinancialCalculationError, "Duplicate fleet allocation"):
            calculate_annual_fleet_cost(plan, (make_fleet_cost(),))

    def test_inconsistent_fleet_totals_cannot_count_one_vessel_twice(self) -> None:
        allocation = replace(
            make_fleet_allocation("S", owned_active=1, owned_laid_up=1),
            owned_available=1,
        )
        plan = FleetPlan((allocation,), ())
        with self.assertRaisesRegex(FinancialCalculationError, "counts are inconsistent"):
            calculate_annual_fleet_cost(plan, (make_fleet_cost(),))

    def test_fuel_cost_uses_report_annual_tons(self) -> None:
        _, _, fuel = synthetic_financial_inputs()
        self.assertEqual(calculate_annual_fuel_cost(fuel, 11), 137.5)

    def test_handling_and_surcharge_use_path_costs(self) -> None:
        cargo, _, _ = synthetic_financial_inputs()
        self.assertEqual(calculate_annual_handling_cost(cargo), (936, 247))

    def test_missing_path_surcharge_is_not_silently_zero(self) -> None:
        malformed_cargo = SimpleNamespace(
            od_allocations=(
                SimpleNamespace(
                    path_flows=(
                        SimpleNamespace(
                            allocated_teu_per_week=TEU(1),
                            path=SimpleNamespace(
                                handling_cost_million_idr_per_teu=RupiahMillion(1)
                            ),
                        ),
                    )
                ),
            )
        )
        with self.assertRaisesRegex(FinancialCalculationError, "transshipment surcharge"):
            calculate_annual_handling_cost(malformed_cargo)

    def test_port_call_cost_is_per_visit_and_not_multiplied_by_fleet_size(self) -> None:
        schedule = SimpleNamespace(
            route_code="R1",
            vessel_type="S",
            frequency_round_trips_per_week=2,
        )
        actual = calculate_annual_port_call_cost(
            (make_route(),),
            (schedule,),
            (make_fleet_cost(),),
            (make_port("A", 2), make_port("B", 0.5)),
        )
        self.assertEqual(actual, 1560)

    def test_integrated_breakdown_and_existing_result_model_fields(self) -> None:
        cargo, fleet, fuel = synthetic_financial_inputs()
        report = calculate_financial_costs(
            cargo_allocation=cargo,
            fleet_plan=fleet,
            fuel_report=fuel,
            tariff_records=(
                TariffRecord("A", "B", RupiahMillion(10), TariffStatus.DEFINED),
                TariffRecord("C", "D", RupiahMillion(20), TariffStatus.DEFINED),
            ),
            fleet_costs=(make_fleet_cost(),),
            route_analyses=(make_route(),),
            schedules=(
                SimpleNamespace(
                    route_code="R1",
                    vessel_type="S",
                    frequency_round_trips_per_week=2,
                ),
            ),
            ports=(make_port("A", 2), make_port("B", 0.5)),
            fuel_price_million_idr_per_ton=11,
        )
        self.assertEqual(report.annual_revenue_million_idr, 4160)
        self.assertEqual(report.annual_fleet_cost_million_idr, 15877.5)
        self.assertEqual(report.annual_fuel_cost_million_idr, 137.5)
        self.assertEqual(report.annual_port_call_cost_million_idr, 1560)
        self.assertEqual(report.annual_handling_cost_million_idr, 936)
        self.assertEqual(report.annual_transshipment_surcharge_million_idr, 247)
        self.assertEqual(report.annual_total_operating_cost_million_idr, 18758)
        self.assertEqual(report.annual_contribution_million_idr, -14598)
        self.assertEqual(report.annual_transported_teu, 260)
        self.assertAlmostEqual(report.cost_per_teu_million_idr, 18758 / 260)

        result = CalculationResult(
            status="complete",
            annual_revenue_million_idr=report.annual_revenue_million_idr,
            annual_operating_cost_million_idr=(
                report.annual_total_operating_cost_million_idr
            ),
            annual_contribution_million_idr=report.annual_contribution_million_idr,
            annual_fuel_tons=fuel.total_annual_fuel_tons,
            total_carried_teu_per_week=cargo.total_allocated_teu_per_week,
        )
        self.assertEqual(result.annual_operating_cost_million_idr, 18758)
        self.assertEqual(result.total_carried_teu_per_week, 5)

    def test_zero_transported_cargo_has_no_cost_per_teu_division(self) -> None:
        cargo = make_cargo()
        report = calculate_financial_costs(
            cargo_allocation=cargo,
            fleet_plan=FleetPlan((), ()),
            fuel_report=FuelConsumptionReport((), 52, FuelTons(0), FuelTons(0)),
            tariff_records=(),
            fleet_costs=(),
            route_analyses=(),
            schedules=(),
            ports=(),
            fuel_price_million_idr_per_ton=11,
        )
        self.assertEqual(report.annual_transported_teu, 0)
        self.assertIsNone(report.cost_per_teu_million_idr)

    def test_transported_teu_reconciles_to_allocated_path_flows(self) -> None:
        cargo, fleet, fuel = synthetic_financial_inputs()
        inconsistent_cargo = replace(
            cargo,
            total_allocated_teu_per_week=TEU(6),
        )
        with self.assertRaisesRegex(
            FinancialCalculationError, "disagrees with the sum"
        ):
            calculate_financial_costs(
                cargo_allocation=inconsistent_cargo,
                fleet_plan=fleet,
                fuel_report=fuel,
                tariff_records=(
                    TariffRecord("A", "B", RupiahMillion(10), TariffStatus.DEFINED),
                    TariffRecord("C", "D", RupiahMillion(20), TariffStatus.DEFINED),
                ),
                fleet_costs=(make_fleet_cost(),),
                route_analyses=(make_route(),),
                schedules=(
                    SimpleNamespace(
                        route_code="R1",
                        vessel_type="S",
                        frequency_round_trips_per_week=2,
                    ),
                ),
                ports=(make_port("A", 2), make_port("B", 0.5)),
                fuel_price_million_idr_per_ton=11,
            )

    def test_nonfinite_negative_and_missing_inputs_fail(self) -> None:
        fuel = FuelConsumptionReport((), 52, FuelTons(0), FuelTons(1))
        for invalid_price in (float("nan"), float("inf"), -1, True):
            with self.subTest(price=invalid_price):
                with self.assertRaises(FinancialCalculationError):
                    calculate_annual_fuel_cost(fuel, invalid_price)
        with self.assertRaisesRegex(FinancialCalculationError, "cannot be negative"):
            calculate_annual_fuel_cost(
                FuelConsumptionReport((), 52, FuelTons(0), FuelTons(-1)), 11
            )
        with self.assertRaisesRegex(FinancialCalculationError, "Missing annual fuel"):
            calculate_annual_fuel_cost(SimpleNamespace(), 11)
        with self.assertRaisesRegex(FinancialCalculationError, "positive integer"):
            calculate_annual_revenue(make_cargo(), (), weeks_per_year=0)


class FinancialIntegrationTests(unittest.TestCase):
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
        cls.fleet_plan = calculate_fleet_plan(
            cls.snapshot,
            cls.routes,
            tuple(requirement_from_schedule(item) for item in cls.schedules),
        )
        cls.fuel_report = calculate_fuel_consumption(cls.snapshot, cls.schedules)
        cls.report = calculate_financial_costs(
            cargo_allocation=cls.cargo,
            fleet_plan=cls.fleet_plan,
            fuel_report=cls.fuel_report,
            tariff_records=cls.snapshot.tariff_records,
            fleet_costs=cls.snapshot.fleet_costs,
            route_analyses=cls.routes,
            schedules=cls.schedules,
            ports=cls.snapshot.ports,
            fuel_price_million_idr_per_ton=(
                cls.snapshot.financial_parameters.fuel_price.normalized_value
            ),
            layup_factor=(
                cls.snapshot.financial_parameters.owned_vessel_layup_rate.normalized_value
                / 100
            ),
            weeks_per_year=cls.snapshot.operational_configuration.operating_weeks_per_year,
            days_per_year=cls.snapshot.operational_configuration.operating_days_per_year,
        )

    def test_processed_outputs_integrate_into_financial_report(self) -> None:
        self.assertEqual(self.cargo.total_allocated_teu_per_week, 714)
        self.assertEqual(
            self.report.annual_transported_teu,
            714 * self.snapshot.operational_configuration.operating_weeks_per_year,
        )
        self.assertEqual(
            self.report.annual_fuel_cost_million_idr,
            self.fuel_report.total_annual_fuel_tons
            * self.snapshot.financial_parameters.fuel_price.normalized_value,
        )
        self.assertEqual(
            self.report.port_call_cost_basis,
            "SOURCE_CONFIRMED_PER_VISIT",
        )
        self.assertEqual(self.report.warnings, ())


if __name__ == "__main__":
    unittest.main()
