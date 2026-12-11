
"""Generate feasible route-vessel-speed-frequency alternatives."""

from __future__ import annotations

import math
from dataclasses import dataclass

from src.calculations.models import (
    CalculationInputSnapshot,
    CargoAllocationPolicy,
    RouteAnalysis,
    ScheduleResult,
    VesselSpecification,
)
from src.calculations.route_calculator import calculate_route_analysis
from src.calculations.schedule import calculate_snapshot_schedule
from src.calculations.vessel_calculator import (
    validate_route_vessel_compatibility,
)


# Study Case LNC 2027 permits only 1 or 2 round trips per week.
STUDY_CASE_MAX_FREQUENCY = 2


@dataclass(frozen=True)
class ServiceAlternative:
    """One feasible service configuration for a candidate route."""

    alternative_id: str
    route: RouteAnalysis
    vessel: VesselSpecification
    schedule: ScheduleResult

    # Physical upper bound based on total available fleet.
    # This is not the Study Case's permitted frequency limit.
    maximum_frequency: int

    @property
    def frequency(self) -> int:
        return self.schedule.frequency_round_trips_per_week

    @property
    def vessels_required(self) -> int:
        return self.schedule.vessels_required

    @property
    def weekly_nominal_capacity_teu(self) -> float:
        return self.vessel.capacity_teu * self.frequency

    @property
    def one_way_transit_days(self) -> float:
        return self.schedule.one_way_transit_days


@dataclass(frozen=True)
class RejectedAlternative:
    """A vessel configuration rejected during feasibility screening."""

    route_code: str
    vessel_type: str
    speed_kn: float
    reason: str


@dataclass(frozen=True)
class AlternativeGenerationResult:
    """All feasible alternatives and documented rejections."""

    alternatives: tuple[ServiceAlternative, ...]
    rejected: tuple[RejectedAlternative, ...]


def _build_fleet_limits(
    snapshot: CalculationInputSnapshot,
) -> dict[str, int]:
    """Return maximum owned-plus-charter vessels by vessel class."""

    limits: dict[str, int] = {}

    for fleet in snapshot.fleet_costs:
        if fleet.vessel_type in limits:
            raise ValueError(
                f"Duplicate fleet-cost record: {fleet.vessel_type}"
            )

        limits[fleet.vessel_type] = (
            fleet.owned_fleet_count
            + fleet.maximum_charter_count
        )

    return limits


def _maximum_frequency(
    cycle_time_days: float,
    maximum_vessels: int,
) -> int:
    """Calculate the physical route frequency bound from fleet availability."""

    if cycle_time_days <= 0:
        raise ValueError("Cycle time must be positive.")

    if maximum_vessels <= 0:
        return 0

    return math.floor(
        (7.0 * maximum_vessels / cycle_time_days) + 1e-10
    )


def generate_service_alternatives(
    snapshot: CalculationInputSnapshot,
    policy: CargoAllocationPolicy | None = None,
) -> AlternativeGenerationResult:
    """
    Generate feasible route-vessel-speed-frequency alternatives.

    Study Case frequency is restricted to 1 or 2 round trips per week.

    The physical frequency bound is still calculated using the total
    available fleet (owned plus maximum charter). However, generated
    alternatives cannot exceed the Study Case frequency limit.

    Aggregate fleet competition between routes must still be enforced
    by the optimization model.
    """

    allocation_policy = policy or CargoAllocationPolicy()
    fleet_limits = _build_fleet_limits(snapshot)

    alternatives: list[ServiceAlternative] = []
    rejected: list[RejectedAlternative] = []

    for route_definition in snapshot.candidate_routes:
        route = calculate_route_analysis(
            route_definition,
            snapshot.distance_matrix,
        )

        for vessel in snapshot.vessel_specifications:
            vessel_type = vessel.vessel_type
            speed = float(vessel.speed_kn)

            if vessel_type not in fleet_limits:
                raise ValueError(
                    f"No fleet-cost record for vessel type {vessel_type}."
                )

            try:
                validate_route_vessel_compatibility(
                    route,
                    vessel_type,
                    snapshot.port_handling_times,
                )
            except ValueError as exc:
                rejected.append(
                    RejectedAlternative(
                        route_code=route.route_code,
                        vessel_type=vessel_type,
                        speed_kn=speed,
                        reason=f"Compatibility: {exc}",
                    )
                )
                continue

            # Frequency 1 is sufficient to obtain cycle time
            # and one-way transit time.
            reference_schedule = calculate_snapshot_schedule(
                route,
                snapshot,
                vessel_type,
                speed,
                1,
            )

            if (
                reference_schedule.one_way_transit_days
                > allocation_policy.maximum_one_way_transit_days
            ):
                rejected.append(
                    RejectedAlternative(
                        route_code=route.route_code,
                        vessel_type=vessel_type,
                        speed_kn=speed,
                        reason=(
                            "One-way transit exceeds policy limit: "
                            f"{reference_schedule.one_way_transit_days:.4f} "
                            f"> "
                            f"{allocation_policy.maximum_one_way_transit_days:.4f} days"
                        ),
                    )
                )
                continue

            physical_maximum_frequency = _maximum_frequency(
                cycle_time_days=reference_schedule.cycle_time_days,
                maximum_vessels=fleet_limits[vessel_type],
            )

            if physical_maximum_frequency < 1:
                rejected.append(
                    RejectedAlternative(
                        route_code=route.route_code,
                        vessel_type=vessel_type,
                        speed_kn=speed,
                        reason="Insufficient fleet for one weekly round trip.",
                    )
                )
                continue

            # Apply the Study Case limit without changing
            # the underlying physical fleet frequency bound.
            permitted_maximum_frequency = min(
                physical_maximum_frequency,
                STUDY_CASE_MAX_FREQUENCY,
            )

            for frequency in range(
                1,
                permitted_maximum_frequency + 1,
            ):
                schedule = calculate_snapshot_schedule(
                    route,
                    snapshot,
                    vessel_type,
                    speed,
                    frequency,
                )

                alternative_id = (
                    f"{route.route_code}-"
                    f"{vessel_type}-"
                    f"{speed:g}kn-"
                    f"{frequency}rtw"
                )

                alternatives.append(
                    ServiceAlternative(
                        alternative_id=alternative_id,
                        route=route,
                        vessel=vessel,
                        schedule=schedule,
                        maximum_frequency=physical_maximum_frequency,
                    )
                )

    alternatives.sort(key=lambda item: item.alternative_id)

    return AlternativeGenerationResult(
        alternatives=tuple(alternatives),
        rejected=tuple(rejected),
    )
