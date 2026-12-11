"""Evaluation pipeline for MILP-optimized maritime service networks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

from src.calculations.capacity import calculate_capacity_report
from src.calculations.cargo_calculator import (
    build_route_services,
    validate_cargo_allocation,
)
from src.calculations.cost_calculator import (
    FinancialCostBreakdown,
    calculate_financial_costs,
)
from src.calculations.emissions_calculator import (
    calculate_environmental_performance,
)
from src.calculations.fuel_calculator import calculate_fuel_consumption
from src.calculations.kpi_calculator import KPIValue, calculate_kpis
from src.calculations.models import (
    AllocationMethod,
    AllocationNetworkScope,
    CargoAllocationPolicy,
    CargoAllocationReport,
    CargoAllocationStatus,
    CargoAllocationReason,
    CargoPath,
    ODCargoAllocation,
    ODPathFlow,
    RouteAnalysis,
    ScheduleResult,
    ServiceLeg,
    TransshipmentSurchargeBasis,
    TEU,
    NauticalMiles,
    RupiahMillion,
)
from src.calculations.route_calculator import calculate_candidate_routes
from src.calculations.schedule import calculate_snapshot_schedule
from src.optimization.fleet_assignment import build_optimized_fleet_plan
from src.optimization.solver import OptimizationSolution
from src.calculations.models import (
    CalculationInputSnapshot,
    CapacityReport,
    EnvironmentalPerformance,
    FleetPlan,
    FuelConsumptionReport,
)


class OptimizedEvaluationError(ValueError):
    """Raised when an optimization solution cannot be evaluated consistently."""


@dataclass(frozen=True)
class OptimizedEvaluation:
    routes: tuple[RouteAnalysis, ...]
    schedules: tuple[ScheduleResult, ...]
    cargo: CargoAllocationReport
    capacity: CapacityReport
    fleet_plan: FleetPlan
    fuel: FuelConsumptionReport
    environmental: EnvironmentalPerformance
    financial: FinancialCostBreakdown
    kpis: tuple[KPIValue, ...]


def _close(
    left: float,
    right: float,
    description: str,
    tolerance: float = 1e-6,
) -> None:
    if not math.isclose(
        float(left),
        float(right),
        rel_tol=0.0,
        abs_tol=tolerance,
    ):
        raise OptimizedEvaluationError(
            f"{description} does not reconcile: "
            f"{left:.9f} versus {right:.9f}."
        )


def _layup_fraction(snapshot: CalculationInputSnapshot) -> float:
    parameter = snapshot.financial_parameters.owned_vessel_layup_rate
    value = float(parameter.normalized_value)
    unit = str(parameter.unit).strip().lower()

    if "%" in unit or "persen" in unit or "percent" in unit:
        value /= 100.0

    if not math.isfinite(value) or not 0 <= value <= 1:
        raise OptimizedEvaluationError(
            f"Invalid normalized lay-up rate: {value}."
        )

    return value


def _build_optimized_cargo_report(
    snapshot: CalculationInputSnapshot,
    solution: OptimizationSolution,
    model,
    services,
) -> CargoAllocationReport:
    """Reconstruct the MILP cargo decision without greedy reallocation."""

    templates = {
        path.path_id: path
        for path in model.cargo_paths.paths
    }

    if len(templates) != len(model.cargo_paths.paths):
        raise OptimizedEvaluationError(
            "Cargo path generation contains duplicate path IDs."
        )

    service_leg_lookup = {
        (leg.service_id, leg.sequence_number): leg
        for service in services
        for leg in service.legs
    }

    flow_by_od: dict[tuple[str, str], list] = {}
    seen_path_ids: set[str] = set()

    for flow in solution.cargo_flows:
        if flow.path_id in seen_path_ids:
            raise OptimizedEvaluationError(
                f"Duplicate optimized cargo path flow: {flow.path_id}."
            )
        seen_path_ids.add(flow.path_id)

        if flow.path_id not in templates:
            raise OptimizedEvaluationError(
                f"Solver references unknown cargo path {flow.path_id}."
            )

        template = templates[flow.path_id]

        if (
            template.origin != flow.origin
            or template.destination != flow.destination
        ):
            raise OptimizedEvaluationError(
                f"OD mismatch for optimized path {flow.path_id}."
            )

        if tuple(template.route_codes) != tuple(flow.route_codes):
            raise OptimizedEvaluationError(
                f"Route sequence mismatch for optimized path {flow.path_id}."
            )

        if tuple(template.port_sequence) != tuple(flow.port_sequence):
            raise OptimizedEvaluationError(
                f"Port sequence mismatch for optimized path {flow.path_id}."
            )

        amount = float(flow.flow_teu_per_week)

        if not math.isfinite(amount) or amount < -1e-8:
            raise OptimizedEvaluationError(
                f"Invalid cargo flow for path {flow.path_id}: {amount}."
            )

        if amount <= 1e-8:
            continue

        flow_by_od.setdefault(
            (flow.origin, flow.destination), []
        ).append(flow)

    od_results = []

    for od_set in model.cargo_paths.od_path_sets:
        pair = (od_set.origin, od_set.destination)
        selected_flows = flow_by_od.get(pair, [])

        path_flows = []
        allocated = 0.0

        for flow in selected_flows:
            template = templates[flow.path_id]

            try:
                legs = tuple(
                    service_leg_lookup[key]
                    for key in template.service_leg_keys
                )
            except KeyError as error:
                raise OptimizedEvaluationError(
                    f"Optimized path {flow.path_id} references "
                    f"a service leg that is not active: {error}."
                ) from error

            path = CargoPath(
                port_sequence=template.port_sequence,
                route_codes=template.route_codes,
                service_legs=legs,
                transshipment_ports=template.transshipment_ports,
                distance_nm=NauticalMiles(template.distance_nm),
                handling_moves=template.handling_moves,
                handling_cost_million_idr_per_teu=RupiahMillion(
                    template.handling_cost_million_idr_per_teu
                ),
                transshipment_surcharge_million_idr_per_teu=RupiahMillion(
                    template.transshipment_surcharge_million_idr_per_teu
                ),
                margin_million_idr_per_teu=RupiahMillion(
                    template.margin_million_idr_per_teu
                ),
            )

            amount = float(flow.flow_teu_per_week)
            path_flows.append(
                ODPathFlow(
                    path=path,
                    allocated_teu_per_week=TEU(amount),
                )
            )
            allocated += amount

        demand = float(od_set.demand_teu_per_week)

        if allocated > demand + 1e-6:
            raise OptimizedEvaluationError(
                f"Optimized allocation exceeds OD demand for {pair}: "
                f"{allocated} > {demand}."
            )

        unserved = max(0.0, demand - allocated)

        if demand <= 1e-8:
            status = CargoAllocationStatus.ZERO_DEMAND
            reasons = ()
        elif unserved <= 1e-6:
            status = CargoAllocationStatus.FULLY_SERVED
            reasons = ()
        elif allocated > 1e-8:
            status = CargoAllocationStatus.PARTIALLY_SERVED_CAPACITY
            reasons = (CargoAllocationReason.VESSEL_CAPACITY_LIMIT,)
        elif od_set.tariff_status.value == "undefined":
            status = CargoAllocationStatus.UNDEFINED_TARIFF
            reasons = (CargoAllocationReason.TARIFF_UNDEFINED,)
        elif not selected_flows:
            status = CargoAllocationStatus.UNSERVED_ROUTE_CONSTRAINT
            reasons = (CargoAllocationReason.NO_ACTIVE_PATH,)
        else:
            status = CargoAllocationStatus.UNSERVED_CAPACITY
            reasons = (CargoAllocationReason.VESSEL_CAPACITY_LIMIT,)

        od_results.append(
            ODCargoAllocation(
                origin=od_set.origin,
                destination=od_set.destination,
                original_demand_teu_per_week=TEU(demand),
                allocated_demand_teu_per_week=TEU(allocated),
                unserved_demand_teu_per_week=TEU(unserved),
                path_flows=tuple(path_flows),
                status=status,
                reason_codes=reasons,
            )
        )

    if len(od_results) != len(snapshot.demand_records):
        raise OptimizedEvaluationError(
            "Generated OD path sets do not cover all source demand records."
        )

    total_demand = sum(
        float(item.original_demand_teu_per_week)
        for item in od_results
    )
    total_allocated = sum(
        float(item.allocated_demand_teu_per_week)
        for item in od_results
    )
    total_unserved = sum(
        float(item.unserved_demand_teu_per_week)
        for item in od_results
    )

    _close(
        total_allocated,
        solution.total_cargo_teu_per_week,
        "MILP cargo total",
    )

    transfer_ports = tuple(
        port
        for port in snapshot.ports
        if port.transshipment_allowed
        and port.transshipment_capacity_teu_per_week is not None
        and port.transshipment_capacity_teu_per_week > 0
    )

    policy = CargoAllocationPolicy()

    report = CargoAllocationReport(
        od_allocations=tuple(od_results),
        services=tuple(services),
        transfer_ports=transfer_ports,
        total_demand_teu_per_week=TEU(total_demand),
        total_allocated_teu_per_week=TEU(total_allocated),
        total_unserved_teu_per_week=TEU(total_unserved),
        max_slot_utilization_fraction=float(
            snapshot.operational_configuration.maximum_slot_utilization_fraction
        ),
        transshipment_surcharge_basis=policy.transshipment_surcharge_basis,
        network_scope=AllocationNetworkScope.CUSTOM,
        allocation_method=AllocationMethod.MILP_OPTIMIZED,
    )

    validate_cargo_allocation(report)

    return report


def evaluate_optimized_solution(
    snapshot: CalculationInputSnapshot,
    model,
    solution: OptimizationSolution,
) -> OptimizedEvaluation:
    """Evaluate a feasible MILP solution using the standard calculation engine."""

    if not solution.feasible:
        raise OptimizedEvaluationError(
            "Cannot evaluate an infeasible optimization solution. "
            f"Solver status: {solution.status_label}; "
            f"message: {solution.message}"
        )

    if not solution.selected_alternatives:
        raise OptimizedEvaluationError(
            "The optimization solution has no selected service alternatives."
        )

    selected = solution.selected_alternatives
    selected_route_codes = tuple(
        item.route_code for item in selected
    )

    if len(selected_route_codes) != len(set(selected_route_codes)):
        raise OptimizedEvaluationError(
            "The solution selects more than one alternative for a route."
        )

    candidate_routes = calculate_candidate_routes(snapshot)
    candidate_lookup = {
        route.route_code: route
        for route in candidate_routes
    }

    try:
        routes = tuple(
            candidate_lookup[code]
            for code in selected_route_codes
        )
    except KeyError as error:
        raise OptimizedEvaluationError(
            f"Selected route is not present in candidate routes: {error}."
        ) from error

    schedules = tuple(
        calculate_snapshot_schedule(
            candidate_lookup[item.route_code],
            snapshot,
            item.vessel_type,
            item.speed_kn,
            item.frequency_round_trips_per_week,
        )
        for item in selected
    )

    services = build_route_services(
        snapshot,
        routes,
        schedules,
    )

    cargo = _build_optimized_cargo_report(
        snapshot,
        solution,
        model,
        services,
    )

    capacity = calculate_capacity_report(cargo)

    fleet_plan = build_optimized_fleet_plan(
        snapshot,
        selected,
    )

    fuel = calculate_fuel_consumption(
        snapshot,
        schedules,
    )

    environmental = calculate_environmental_performance(
        snapshot,
        fuel,
        cargo,
    )

    financial = calculate_financial_costs(
        cargo_allocation=cargo,
        fleet_plan=fleet_plan,
        fuel_report=fuel,
        tariff_records=snapshot.tariff_records,
        fleet_costs=snapshot.fleet_costs,
        route_analyses=routes,
        schedules=schedules,
        ports=snapshot.ports,
        fuel_price_million_idr_per_ton=float(
            snapshot.financial_parameters.fuel_price.normalized_value
        ),
        layup_factor=_layup_fraction(snapshot),
        weeks_per_year=snapshot.operational_configuration.operating_weeks_per_year,
        days_per_year=snapshot.operational_configuration.operating_days_per_year,
    )

    kpis = calculate_kpis(
        cargo=cargo,
        capacity=capacity,
        route_analyses=routes,
        schedules=schedules,
        financial=financial,
        environmental=environmental,
        ports=snapshot.ports,
    )

    return OptimizedEvaluation(
        routes=routes,
        schedules=schedules,
        cargo=cargo,
        capacity=capacity,
        fleet_plan=fleet_plan,
        fuel=fuel,
        environmental=environmental,
        financial=financial,
        kpis=kpis,
    )
