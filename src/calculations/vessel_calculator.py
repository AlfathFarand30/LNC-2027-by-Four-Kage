"""Vessel-route feasibility and non-overlapping fleet assignment planning."""

from __future__ import annotations

import math
from collections.abc import Sequence

from src.calculations.models import (
    CalculationInputSnapshot,
    FleetPlan,
    FleetTypeAllocation,
    HandlingStatus,
    PortHandlingTime,
    RouteAnalysis,
    ScheduleResult,
    VesselInstanceAssignment,
    VesselOwnership,
    VesselRouteRequirement,
)


class VesselCompatibilityError(ValueError):
    """Raised when a vessel class cannot operate on a route."""


class VesselAssignmentError(ValueError):
    """Raised when fleet requirements or assignments exceed available vessels."""


def validate_route_vessel_compatibility(
    route: RouteAnalysis,
    vessel_type: str,
    handling_times: Sequence[PortHandlingTime],
) -> None:
    """Reject explicit route restrictions and any disallowed vessel-port call."""
    if vessel_type not in {"S", "M", "L"}:
        raise VesselCompatibilityError(f"Unknown vessel class {vessel_type!r}.")
    if route.route_code in {"R4", "R8"} and vessel_type not in {"S", "M"}:
        raise VesselCompatibilityError(
            f"{route.route_code} is restricted to vessel classes S or M."
        )

    records = {
        (record.vessel_type, record.port_code): record
        for record in handling_times
    }
    visited_ports = tuple(dict.fromkeys(route.full_round_trip_sequence))
    for port_code in visited_ports:
        record = records.get((vessel_type, port_code))
        if record is None:
            raise VesselCompatibilityError(
                f"Missing handling-compatibility data for {vessel_type}/{port_code}."
            )
        if record.status is HandlingStatus.NOT_ALLOWED or record.hours_per_call is None:
            raise VesselCompatibilityError(
                f"Vessel {vessel_type} is NOT_ALLOWED to serve {port_code} on {route.route_code}."
            )


def validate_vessel_assignments(
    assignments: Sequence[VesselInstanceAssignment],
    routes: Sequence[RouteAnalysis],
    snapshot: CalculationInputSnapshot,
) -> None:
    """Validate route feasibility, inventory limits, and unique simultaneous use."""
    route_by_code = {route.route_code: route for route in routes}
    if len(route_by_code) != len(routes):
        raise VesselAssignmentError("Route analyses contain duplicate route codes.")
    fleet_by_type = {fleet.vessel_type: fleet for fleet in snapshot.fleet_costs}
    used_ids: set[str] = set()
    owned_counts: dict[str, int] = {}
    charter_counts: dict[str, int] = {}
    for assignment in assignments:
        if not assignment.vessel_id.strip():
            raise VesselAssignmentError("Vessel assignment has an empty vessel_id.")
        if assignment.vessel_id in used_ids:
            raise VesselAssignmentError(
                f"Vessel {assignment.vessel_id!r} is assigned more than once concurrently."
            )
        used_ids.add(assignment.vessel_id)
        route = route_by_code.get(assignment.route_code)
        if route is None:
            raise VesselAssignmentError(
                f"Assignment references unknown route {assignment.route_code!r}."
            )
        if assignment.vessel_type not in fleet_by_type:
            raise VesselAssignmentError(
                f"Assignment references unknown vessel class {assignment.vessel_type!r}."
            )
        try:
            validate_route_vessel_compatibility(
                route, assignment.vessel_type, snapshot.port_handling_times
            )
        except VesselCompatibilityError as error:
            raise VesselAssignmentError(str(error)) from error
        if assignment.ownership is VesselOwnership.OWNED:
            owned_counts[assignment.vessel_type] = (
                owned_counts.get(assignment.vessel_type, 0) + 1
            )
        elif assignment.ownership is VesselOwnership.CHARTERED:
            charter_counts[assignment.vessel_type] = (
                charter_counts.get(assignment.vessel_type, 0) + 1
            )
        else:
            raise VesselAssignmentError(
                f"Unsupported ownership value {assignment.ownership!r}."
            )

    for vessel_type, fleet in fleet_by_type.items():
        if owned_counts.get(vessel_type, 0) > fleet.owned_fleet_count:
            raise VesselAssignmentError(
                f"Assignments exceed owned {vessel_type} fleet "
                f"({fleet.owned_fleet_count})."
            )
        if charter_counts.get(vessel_type, 0) > fleet.maximum_charter_count:
            raise VesselAssignmentError(
                f"Assignments exceed maximum chartered {vessel_type} fleet "
                f"({fleet.maximum_charter_count})."
            )


def requirement_from_schedule(schedule: ScheduleResult) -> VesselRouteRequirement:
    """Convert the schedule's derived vessel need into a fleet requirement."""
    return VesselRouteRequirement(
        route_code=schedule.route_code,
        vessel_type=schedule.vessel_type,
        vessels_required=schedule.vessels_required,
    )


def calculate_fleet_plan(
    snapshot: CalculationInputSnapshot,
    routes: Sequence[RouteAnalysis],
    requirements: Sequence[VesselRouteRequirement],
) -> FleetPlan:
    """Choose active-owned versus chartered vessels by marginal daily cost.

    Requirements are treated as concurrent: without a published departure
    timetable, vessels are not time-shared between routes. Inactive owned ships
    incur the source lay-up rate; activating one is compared with the daily
    charter rate, rather than applying an owned-first rule. Exact-cost ties
    select the mix with more active owned vessels; tied mixes have equal cost.
    """
    route_by_code = {route.route_code: route for route in routes}
    if len(route_by_code) != len(routes):
        raise VesselAssignmentError("Route analyses contain duplicate route codes.")
    seen_routes: set[str] = set()
    required_by_type: dict[str, int] = {}
    requirements_by_type: dict[str, list[VesselRouteRequirement]] = {}
    for requirement in requirements:
        if requirement.route_code in seen_routes:
            raise VesselAssignmentError(
                f"More than one vessel-type requirement was supplied for route "
                f"{requirement.route_code!r}."
            )
        seen_routes.add(requirement.route_code)
        if (
            isinstance(requirement.vessels_required, bool)
            or not isinstance(requirement.vessels_required, int)
            or requirement.vessels_required <= 0
        ):
            raise VesselAssignmentError(
                f"{requirement.route_code}: vessels_required must be a positive integer."
            )
        route = route_by_code.get(requirement.route_code)
        if route is None:
            raise VesselAssignmentError(
                f"Requirement references unknown route {requirement.route_code!r}."
            )
        try:
            validate_route_vessel_compatibility(
                route, requirement.vessel_type, snapshot.port_handling_times
            )
        except VesselCompatibilityError as error:
            raise VesselAssignmentError(str(error)) from error
        required_by_type[requirement.vessel_type] = (
            required_by_type.get(requirement.vessel_type, 0)
            + requirement.vessels_required
        )
        requirements_by_type.setdefault(requirement.vessel_type, []).append(requirement)

    fleet_by_type = {fleet.vessel_type: fleet for fleet in snapshot.fleet_costs}
    unknown_types = set(required_by_type) - set(fleet_by_type)
    if unknown_types:
        raise VesselAssignmentError(
            f"No fleet inventory/cost data for vessel classes {sorted(unknown_types)!r}."
        )
    layup_percent = snapshot.financial_parameters.owned_vessel_layup_rate.normalized_value
    if not 0 <= layup_percent <= 100:
        raise VesselAssignmentError("Owned-vessel lay-up rate must be in [0, 100]%.")
    layup_fraction = layup_percent / 100.0

    allocations: list[FleetTypeAllocation] = []
    assignments: list[VesselInstanceAssignment] = []
    for vessel_type, fleet in fleet_by_type.items():
        required_count = required_by_type.get(vessel_type, 0)
        if required_count > fleet.owned_fleet_count + fleet.maximum_charter_count:
            raise VesselAssignmentError(
                f"Vessel {vessel_type}: {required_count} required but only "
                f"{fleet.owned_fleet_count + fleet.maximum_charter_count} available."
            )
        marginal_owned = (
            fleet.owned_fixed_cost_million_idr_per_day * (1.0 - layup_fraction)
        )
        minimum_active_owned = max(
            0, required_count - fleet.maximum_charter_count
        )
        maximum_active_owned = min(required_count, fleet.owned_fleet_count)
        candidate_mix: list[tuple[float, int]] = []
        for active_owned in range(minimum_active_owned, maximum_active_owned + 1):
            chartered = required_count - active_owned
            daily_cost = (
                active_owned * fleet.owned_fixed_cost_million_idr_per_day
                + (fleet.owned_fleet_count - active_owned)
                * fleet.owned_fixed_cost_million_idr_per_day
                * layup_fraction
                + chartered * fleet.charter_cost_million_idr_per_day
            )
            candidate_mix.append((daily_cost, active_owned))
        if required_count:
            if not candidate_mix:
                raise VesselAssignmentError(
                    f"Vessel {vessel_type}: no feasible owned/chartered fleet mix."
                )
            lowest_cost = min(cost for cost, _ in candidate_mix)
            active_owned = max(
                count
                for cost, count in candidate_mix
                if math.isclose(cost, lowest_cost, rel_tol=0.0, abs_tol=1e-9)
            )
        else:
            active_owned = 0
        chartered = required_count - active_owned
        laid_up = fleet.owned_fleet_count - active_owned
        allocations.append(
            FleetTypeAllocation(
                vessel_type=vessel_type,
                vessels_required=required_count,
                owned_available=fleet.owned_fleet_count,
                charter_available=fleet.maximum_charter_count,
                owned_active=active_owned,
                chartered=chartered,
                owned_laid_up=laid_up,
                marginal_owned_activation_million_idr_per_day=marginal_owned,
                charter_cost_million_idr_per_day=fleet.charter_cost_million_idr_per_day,
            )
        )

        owned_index = 1
        charter_index = 1
        owned_remaining = active_owned
        for requirement in requirements_by_type.get(vessel_type, []):
            for _ in range(requirement.vessels_required):
                if owned_remaining:
                    ownership = VesselOwnership.OWNED
                    vessel_id = f"{vessel_type}-owned-{owned_index}"
                    owned_index += 1
                    owned_remaining -= 1
                else:
                    ownership = VesselOwnership.CHARTERED
                    vessel_id = f"{vessel_type}-chartered-{charter_index}"
                    charter_index += 1
                assignments.append(
                    VesselInstanceAssignment(
                        vessel_id=vessel_id,
                        vessel_type=vessel_type,
                        ownership=ownership,
                        route_code=requirement.route_code,
                    )
                )

    validate_vessel_assignments(assignments, routes, snapshot)
    return FleetPlan(tuple(allocations), tuple(assignments))