
"""Aggregate existing calculation reports into comparable KPI values."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

from src.calculations.cost_calculator import FinancialCostBreakdown
from src.calculations.emissions_calculator import EnvironmentalPerformance
from src.calculations.models import (
    CapacityReport,
    CargoAllocationReport,
    PortInfo,
    RouteAnalysis,
    ScheduleResult,
)


class KPICategory(str, Enum):
    OPERATIONAL = "operational"
    FINANCIAL = "financial"
    ENVIRONMENTAL = "environmental"
    CAPACITY = "capacity"


@dataclass(frozen=True)
class KPIValue:
    key: str
    name: str
    category: KPICategory
    unit: str
    value: float | None
    source: str


def _number(value: float, description: str) -> float:
    """Convert a value to a finite float."""

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(
            f"{description} must be a finite number."
        ) from error

    if not math.isfinite(result):
        raise ValueError(
            f"{description} must be a finite number."
        )

    return result


def _validate_service_leg_mapping(
    capacity: CapacityReport,
    routes: Sequence[RouteAnalysis],
) -> tuple[
    dict[tuple[str, int], float],
    dict[tuple[str, int], Any],
]:
    """Validate one-to-one mapping between route legs and capacity rows."""

    distance_by_leg: dict[tuple[str, int], float] = {}
    route_codes: set[str] = set()

    for route in routes:
        if route.route_code in route_codes:
            raise ValueError(
                f"Duplicate route analysis for {route.route_code}."
            )

        route_codes.add(route.route_code)

        for leg in (*route.outbound_legs, *route.return_legs):
            if leg.route_code != route.route_code:
                raise ValueError(
                    f"Route {route.route_code} contains a leg "
                    f"belonging to {leg.route_code}."
                )

            key = (leg.route_code, leg.sequence_number)

            if key in distance_by_leg:
                raise ValueError(
                    f"Duplicate route leg identity: {key}."
                )

            distance = _number(
                leg.distance_nm,
                f"{route.route_code} leg distance",
            )

            if distance <= 0:
                raise ValueError(
                    f"Route leg {key} must have positive distance."
                )

            distance_by_leg[key] = distance

    capacity_by_leg: dict[tuple[str, int], Any] = {}

    for row in capacity.service_leg_loads:
        key = (row.route_code, row.sequence_number)

        if key in capacity_by_leg:
            raise ValueError(
                f"Duplicate capacity service-leg identity: {key}."
            )

        load = _number(row.load_teu_per_week, "Leg load")
        nominal_capacity = _number(
            row.nominal_capacity_teu_per_week,
            "Leg capacity",
        )

        if load < 0:
            raise ValueError(
                f"Leg load for {key} cannot be negative."
            )

        if nominal_capacity <= 0:
            raise ValueError(
                f"Leg capacity for {key} must be positive."
            )

        capacity_by_leg[key] = row

    route_keys = set(distance_by_leg)
    capacity_keys = set(capacity_by_leg)

    missing_capacity = route_keys - capacity_keys
    unmatched_capacity = capacity_keys - route_keys

    if missing_capacity or unmatched_capacity:
        raise ValueError(
            "Route and capacity service-leg mappings do not match. "
            f"Missing capacity rows: {sorted(missing_capacity)}. "
            f"Unmatched capacity rows: {sorted(unmatched_capacity)}."
        )

    return distance_by_leg, capacity_by_leg


def _weighted_utilization(
    keys: set[tuple[str, int]],
    distance_by_leg: dict[tuple[str, int], float],
    capacity_by_leg: dict[tuple[str, int], Any],
) -> float | None:
    """Calculate distance-weighted utilization for selected service legs."""

    if not keys:
        return None

    weighted_load = 0.0
    weighted_capacity = 0.0

    for key in keys:
        row = capacity_by_leg[key]
        distance = distance_by_leg[key]

        weighted_load += (
            _number(row.load_teu_per_week, "Leg load") * distance
        )

        weighted_capacity += (
            _number(
                row.nominal_capacity_teu_per_week,
                "Leg capacity",
            )
            * distance
        )

    if weighted_capacity <= 0:
        return None

    return weighted_load / weighted_capacity


def _directional_utilization(
    routes: Sequence[RouteAnalysis],
    direction: str,
    distance_by_leg: dict[tuple[str, int], float],
    capacity_by_leg: dict[tuple[str, int], Any],
) -> float | None:
    """Calculate outbound or return utilization as a percentage."""

    if direction not in {"outbound", "return"}:
        raise ValueError(
            f"Unsupported utilization direction: {direction}."
        )

    selected_keys: set[tuple[str, int]] = set()

    for route in routes:
        legs = (
            route.outbound_legs
            if direction == "outbound"
            else route.return_legs
        )

        for leg in legs:
            selected_keys.add(
                (leg.route_code, leg.sequence_number)
            )

    ratio = _weighted_utilization(
        selected_keys,
        distance_by_leg,
        capacity_by_leg,
    )

    return None if ratio is None else 100 * ratio


def calculate_kpis(
    *,
    cargo: CargoAllocationReport,
    capacity: CapacityReport,
    route_analyses: Sequence[RouteAnalysis],
    schedules: Sequence[ScheduleResult],
    financial: FinancialCostBreakdown,
    environmental: EnvironmentalPerformance,
    ports: Sequence[PortInfo],
) -> tuple[KPIValue, ...]:
    """Build comparable KPIs from existing calculation reports."""

    # =========================================================
    # 1. OPERATIONAL TOTALS
    # =========================================================

    demand = _number(
        cargo.total_demand_teu_per_week,
        "Total demand",
    )

    transported = _number(
        cargo.total_allocated_teu_per_week,
        "Transported cargo",
    )

    unserved = _number(
        cargo.total_unserved_teu_per_week,
        "Unserved demand",
    )

    fulfillment = (
        100 * transported / demand
        if demand
        else None
    )

    # =========================================================
    # 2. CAPACITY UTILIZATION VALIDATION
    # =========================================================

    distance_by_leg, capacity_by_leg = (
        _validate_service_leg_mapping(
            capacity,
            route_analyses,
        )
    )

    all_leg_keys = set(distance_by_leg)

    total_utilization_ratio = _weighted_utilization(
        all_leg_keys,
        distance_by_leg,
        capacity_by_leg,
    )

    reported_total_utilization = _number(
        capacity.network_slot_utilization,
        "Slot utilization",
    )

    if total_utilization_ratio is not None and not math.isclose(
        reported_total_utilization,
        total_utilization_ratio,
        rel_tol=1e-9,
        abs_tol=1e-12,
    ):
        raise ValueError(
            "Total slot utilization is inconsistent with "
            "distance-weighted service-leg loads. "
            f"Reported: {reported_total_utilization:.12f}; "
            f"calculated: {total_utilization_ratio:.12f}."
        )

    total_utilization_pct = (
        None
        if total_utilization_ratio is None
        else 100 * total_utilization_ratio
    )

    outbound_utilization_pct = _directional_utilization(
        route_analyses,
        "outbound",
        distance_by_leg,
        capacity_by_leg,
    )

    return_utilization_pct = _directional_utilization(
        route_analyses,
        "return",
        distance_by_leg,
        capacity_by_leg,
    )

    # =========================================================
    # 3. PORT FULFILLMENT AND PORT CALLS
    # =========================================================

    port_demand = {
        port.port_code: 0.0
        for port in ports
    }

    port_allocated = {
        port.port_code: 0.0
        for port in ports
    }

    port_calls = {
        port.port_code: 0.0
        for port in ports
    }

    if len(port_demand) != len(ports):
        raise ValueError(
            "Port master contains duplicate port codes."
        )

    for allocation in cargo.od_allocations:
        if (
            allocation.origin not in port_demand
            or allocation.destination not in port_demand
        ):
            raise ValueError(
                "Cargo allocation references an unknown port in "
                f"{allocation.origin}/{allocation.destination}."
            )

        od_demand = _number(
            allocation.original_demand_teu_per_week,
            "OD demand",
        )

        od_allocated = _number(
            allocation.allocated_demand_teu_per_week,
            "OD transported cargo",
        )

        port_demand[allocation.origin] += od_demand
        port_demand[allocation.destination] += od_demand

        port_allocated[allocation.origin] += od_allocated
        port_allocated[allocation.destination] += od_allocated

    schedule_by_route = {
        schedule.route_code: schedule
        for schedule in schedules
    }

    if len(schedule_by_route) != len(schedules):
        raise ValueError(
            "Schedules contain duplicate route codes."
        )

    for route in route_analyses:
        schedule = schedule_by_route.get(route.route_code)

        if schedule is None:
            raise ValueError(
                f"Missing schedule for route {route.route_code}."
            )

        frequency = _number(
            schedule.frequency_round_trips_per_week,
            f"{route.route_code} frequency",
        )

        for visit in route.port_visits:
            if visit.port_code not in port_calls:
                raise ValueError(
                    f"Route {route.route_code} visits unknown "
                    f"port {visit.port_code}."
                )

            port_calls[visit.port_code] += (
                _number(
                    visit.visits_per_round_trip,
                    "Port visits",
                )
                * frequency
            )

    # =========================================================
    # 4. OPERATIONAL KPI VALUES
    # =========================================================

    values = [
        KPIValue(
            "demand_total_teu_per_week",
            "Total demand",
            KPICategory.OPERATIONAL,
            "TEU/week",
            demand,
            "CargoAllocationReport.total_demand_teu_per_week",
        ),
        KPIValue(
            "transported_cargo_teu_per_week",
            "Transported cargo",
            KPICategory.OPERATIONAL,
            "TEU/week",
            transported,
            "CargoAllocationReport.total_allocated_teu_per_week",
        ),
        KPIValue(
            "unserved_demand_teu_per_week",
            "Unserved demand",
            KPICategory.OPERATIONAL,
            "TEU/week",
            unserved,
            "CargoAllocationReport.total_unserved_teu_per_week",
        ),
        KPIValue(
            "demand_fulfillment_pct",
            "Demand fulfillment",
            KPICategory.OPERATIONAL,
            "%",
            fulfillment,
            "CargoAllocationReport allocated / total demand",
        ),
        KPIValue(
            "slot_utilization_total_pct",
            "Total slot utilization",
            KPICategory.OPERATIONAL,
            "%",
            total_utilization_pct,
            "CapacityReport service-leg loads weighted by all route-leg distances",
        ),
        KPIValue(
            "slot_utilization_outbound_pct",
            "Outbound slot utilization",
            KPICategory.OPERATIONAL,
            "%",
            outbound_utilization_pct,
            "CapacityReport service-leg loads weighted by RouteAnalysis outbound distance",
        ),
        KPIValue(
            "slot_utilization_return_pct",
            "Return slot utilization",
            KPICategory.OPERATIONAL,
            "%",
            return_utilization_pct,
            "CapacityReport service-leg loads weighted by RouteAnalysis return distance",
        ),
    ]

    for port in ports:
        code = port.port_code

        port_fulfillment = (
            100 * port_allocated[code] / port_demand[code]
            if port_demand[code]
            else None
        )

        values.extend(
            (
                KPIValue(
                    f"port_fulfillment.{code}",
                    f"{code} demand fulfillment",
                    KPICategory.OPERATIONAL,
                    "%",
                    port_fulfillment,
                    "ODCargoAllocation demand and allocated totals by endpoint",
                ),
                KPIValue(
                    f"port_calls.{code}",
                    f"{code} calls per week",
                    KPICategory.OPERATIONAL,
                    "calls/week",
                    port_calls[code],
                    "RouteAnalysis.port_visits × ScheduleResult frequency",
                ),
            )
        )

    # =========================================================
    # 5. FINANCIAL KPI VALUES
    # =========================================================

    million_to_billion = 1_000.0

    financial_values = (
        (
            "annual_revenue_billion_idr",
            "Annual revenue",
            financial.annual_revenue_million_idr,
            "annual_revenue_million_idr",
        ),
        (
            "annual_fleet_cost_billion_idr",
            "Annual fleet cost",
            financial.annual_fleet_cost_million_idr,
            "annual_fleet_cost_million_idr",
        ),
        (
            "annual_fuel_cost_billion_idr",
            "Annual fuel cost",
            financial.annual_fuel_cost_million_idr,
            "annual_fuel_cost_million_idr",
        ),
        (
            "annual_port_call_cost_billion_idr",
            "Annual port-call cost",
            financial.annual_port_call_cost_million_idr,
            "annual_port_call_cost_million_idr",
        ),
        (
            "annual_handling_cost_billion_idr",
            "Annual handling cost",
            financial.annual_handling_cost_million_idr,
            "annual_handling_cost_million_idr",
        ),
        (
            "annual_transshipment_surcharge_billion_idr",
            "Annual transshipment surcharge",
            financial.annual_transshipment_surcharge_million_idr,
            "annual_transshipment_surcharge_million_idr",
        ),
        (
            "annual_handling_transshipment_billion_idr",
            "Annual handling and transshipment",
            financial.annual_total_handling_transshipment_million_idr,
            "annual_total_handling_transshipment_million_idr",
        ),
        (
            "annual_operating_cost_billion_idr",
            "Annual operating cost",
            financial.annual_total_operating_cost_million_idr,
            "annual_total_operating_cost_million_idr",
        ),
        (
            "annual_contribution_billion_idr",
            "Annual contribution",
            financial.annual_contribution_million_idr,
            "annual_contribution_million_idr",
        ),
    )

    values.extend(
        KPIValue(
            key,
            name,
            KPICategory.FINANCIAL,
            "Rp billion/year",
            _number(amount, name) / million_to_billion,
            f"FinancialCostBreakdown.{field_name} / 1,000",
        )
        for key, name, amount, field_name in financial_values
    )

    values.extend(
        (
            KPIValue(
                "annual_transported_teu",
                "Annual transported TEU",
                KPICategory.FINANCIAL,
                "TEU/year",
                _number(
                    financial.annual_transported_teu,
                    "Annual transported TEU",
                ),
                "FinancialCostBreakdown.annual_transported_teu",
            ),
            KPIValue(
                "cost_per_teu_million_idr",
                "Cost per transported TEU",
                KPICategory.FINANCIAL,
                "Rp million/TEU",
                (
                    None
                    if financial.cost_per_teu_million_idr is None
                    else _number(
                        financial.cost_per_teu_million_idr,
                        "Cost per TEU",
                    )
                ),
                "FinancialCostBreakdown.cost_per_teu_million_idr",
            ),
        )
    )

    # =========================================================
    # 6. ENVIRONMENTAL KPI VALUES
    # =========================================================

    environmental_values = (
        KPIValue(
            "annual_fuel_tons",
            "Annual fuel consumption",
            KPICategory.ENVIRONMENTAL,
            "tons/year",
            _number(
                environmental.annual_fuel_tons,
                "Annual fuel",
            ),
            "EnvironmentalPerformance.annual_fuel_tons",
        ),
        KPIValue(
            "annual_co2_tons",
            "Annual CO2 emissions",
            KPICategory.ENVIRONMENTAL,
            "tons/year",
            _number(
                environmental.annual_co2_tons,
                "Annual CO2",
            ),
            "EnvironmentalPerformance.annual_co2_tons",
        ),
        KPIValue(
            "annual_co2_kg",
            "Annual CO2 emissions (kg)",
            KPICategory.ENVIRONMENTAL,
            "kg/year",
            _number(
                environmental.annual_co2_kg,
                "Annual CO2 kg",
            ),
            "EnvironmentalPerformance.annual_co2_kg",
        ),
        KPIValue(
            "annual_transport_work_teu_km",
            "Annual OD-based transport work",
            KPICategory.ENVIRONMENTAL,
            "TEU-km/year",
            _number(
                environmental.annual_transport_work_teu_km,
                "Annual OD-based transport work",
            ),
            "EnvironmentalPerformance.annual_transport_work_teu_km",
        ),
        KPIValue(
            "co2_intensity_kg_per_teu_km",
            "OD-based CO2 intensity",
            KPICategory.ENVIRONMENTAL,
            "kg CO2/TEU-km",
            (
                None
                if environmental.co2_intensity_kg_per_teu_km is None
                else _number(
                    environmental.co2_intensity_kg_per_teu_km,
                    "OD-based CO2 intensity",
                )
            ),
            "EnvironmentalPerformance.co2_intensity_kg_per_teu_km",
        ),
        KPIValue(
            "annual_network_transport_work_teu_km",
            "Annual network transport work",
            KPICategory.ENVIRONMENTAL,
            "TEU-km/year",
            _number(
                environmental.annual_network_transport_work_teu_km,
                "Annual network transport work",
            ),
            "EnvironmentalPerformance.annual_network_transport_work_teu_km",
        ),
        KPIValue(
            "network_co2_intensity_kg_per_teu_km",
            "Network CO2 intensity",
            KPICategory.ENVIRONMENTAL,
            "kg CO2/TEU-km",
            (
                None
                if environmental.network_co2_intensity_kg_per_teu_km is None
                else _number(
                    environmental.network_co2_intensity_kg_per_teu_km,
                    "Network CO2 intensity",
                )
            ),
            "EnvironmentalPerformance.network_co2_intensity_kg_per_teu_km",
        ),
    )

    values.extend(environmental_values)

    # =========================================================
    # 7. CAPACITY KPI VALUES
    # =========================================================

    values.extend(
        (
            KPIValue(
                "capacity_violation_records",
                "Capacity violation records",
                KPICategory.CAPACITY,
                "records",
                float(len(capacity.violations)),
                "CapacityReport.violations (service-leg, directed-leg, and yard records)",
            ),
            KPIValue(
                "yard_capacity_violation_records",
                "Yard capacity violation records",
                KPICategory.CAPACITY,
                "records",
                float(
                    sum(
                        1
                        for violation in capacity.violations
                        if violation.resource_type == "transfer_yard"
                    )
                ),
                "CapacityReport.violations with resource_type='transfer_yard'",
            ),
        )
    )

    return tuple(values)
