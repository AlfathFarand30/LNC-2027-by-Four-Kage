
"""Convert optimizer-selected services into a validated fleet plan."""

from __future__ import annotations

from collections.abc import Sequence

from src.calculations.models import (
    CalculationInputSnapshot,
    FleetPlan,
    VesselRouteRequirement,
)
from src.calculations.route_calculator import calculate_candidate_routes
from src.calculations.vessel_calculator import (
    VesselAssignmentError,
    calculate_fleet_plan,
)
from src.optimization.solver import SelectedService


class OptimizationFleetAssignmentError(ValueError):
    """Raised when selected services cannot form a valid fleet plan."""


def build_optimized_fleet_plan(
    snapshot: CalculationInputSnapshot,
    selected_alternatives: Sequence[SelectedService],
) -> FleetPlan:
    """Build a validated fleet plan from solver-selected services.

    Route analysis is retrieved from the calculation engine.
    Vessel requirements are taken directly from SelectedService.
    Fleet inventory, chartering, lay-up, compatibility, and vessel
    assignment validation remain delegated to calculate_fleet_plan().
    """
    route_lookup = {
        route.route_code: route
        for route in calculate_candidate_routes(snapshot)
    }

    seen_routes: set[str] = set()
    seen_alternative_ids: set[str] = set()
    requirements: list[VesselRouteRequirement] = []
    selected_routes = []

    for service in selected_alternatives:
        alternative_id = service.alternative_id
        route_code = service.route_code
        vessel_type = service.vessel_type
        frequency = service.frequency_round_trips_per_week
        vessels_required = service.vessels_required

        if not alternative_id.strip():
            raise OptimizationFleetAssignmentError(
                "Selected service has an empty alternative_id."
            )

        if alternative_id in seen_alternative_ids:
            raise OptimizationFleetAssignmentError(
                f"Duplicate selected alternative ID: {alternative_id!r}."
            )

        seen_alternative_ids.add(alternative_id)

        if route_code in seen_routes:
            raise OptimizationFleetAssignmentError(
                f"More than one service was selected for route "
                f"{route_code!r}."
            )

        seen_routes.add(route_code)

        route = route_lookup.get(route_code)
        if route is None:
            raise OptimizationFleetAssignmentError(
                f"Unknown selected route: {route_code!r}."
            )

        if (
            isinstance(frequency, bool)
            or not isinstance(frequency, int)
            or frequency <= 0
        ):
            raise OptimizationFleetAssignmentError(
                f"{route_code}: frequency must be a positive integer."
            )

        if (
            isinstance(vessels_required, bool)
            or not isinstance(vessels_required, int)
            or vessels_required <= 0
        ):
            raise OptimizationFleetAssignmentError(
                f"{route_code}: vessels_required must be a positive integer."
            )

        selected_routes.append(route)

        requirements.append(
            VesselRouteRequirement(
                route_code=route_code,
                vessel_type=vessel_type,
                vessels_required=vessels_required,
            )
        )

    try:
        return calculate_fleet_plan(
            snapshot=snapshot,
            routes=tuple(selected_routes),
            requirements=tuple(requirements),
        )
    except VesselAssignmentError as error:
        raise OptimizationFleetAssignmentError(
            f"Unable to build optimized fleet plan: {error}"
        ) from error
