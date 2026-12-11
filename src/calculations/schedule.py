"""Time, handling, cycle, transit, and fleet-frequency calculations."""

from __future__ import annotations

import math
from collections.abc import Sequence

from src.calculations.models import (
    CalculationInputSnapshot,
    HandlingStatus,
    PortHandlingTime,
    RouteAnalysis,
    ScheduleResult,
    VesselSpecification,
)
from src.calculations.units import (
    DAYS_PER_WEEK,
    HOURS_PER_DAY,
    Days,
    Hours,
    Knots,
)


class ScheduleCalculationError(ValueError):
    """Raised when vessel speed, route stops, or handling inputs are invalid."""


def _handling_hours_by_port(
    vessel_type: str,
    port_codes: Sequence[str],
    handling_times: Sequence[PortHandlingTime],
) -> float:
    relevant = {
        record.port_code: record
        for record in handling_times
        if record.vessel_type == vessel_type
    }
    if len(relevant) != sum(
        1 for record in handling_times if record.vessel_type == vessel_type
    ):
        raise ScheduleCalculationError(
            f"Duplicate handling-time record for vessel class {vessel_type}."
        )
    total = 0.0
    for port_code in port_codes:
        record = relevant.get(port_code)
        if record is None:
            raise ScheduleCalculationError(
                f"Missing handling time for vessel {vessel_type} at {port_code}."
            )
        if record.status is HandlingStatus.NOT_ALLOWED or record.hours_per_call is None:
            raise ScheduleCalculationError(
                f"Vessel {vessel_type} is NOT_ALLOWED to call at {port_code}."
            )
        hours = float(record.hours_per_call)
        if not math.isfinite(hours) or hours < 0:
            raise ScheduleCalculationError(
                f"Invalid handling time for vessel {vessel_type} at {port_code}: {hours}."
            )
        total += hours
    return total


def calculate_route_schedule(
    route: RouteAnalysis,
    vessel: VesselSpecification,
    handling_times: Sequence[PortHandlingTime],
    frequency_round_trips_per_week: int,
) -> ScheduleResult:
    """Calculate schedule duration and vessel count for one route-vessel choice.

    Handling is charged once for each port in the source service-stop sequence.
    The sequence includes the initial departure call and excludes the final
    arrival back at the origin; this reproduces the Appendix 2 R1 accounting.
    """
    if (
        isinstance(frequency_round_trips_per_week, bool)
        or not isinstance(frequency_round_trips_per_week, int)
        or frequency_round_trips_per_week <= 0
    ):
        raise ScheduleCalculationError("Round-trip frequency must be a positive integer.")
    if vessel.speed_kn <= 0 or not math.isfinite(vessel.speed_kn):
        raise ScheduleCalculationError(
            f"Vessel {vessel.vessel_type} speed must be a positive finite value."
        )
    if vessel.speed_kn > vessel.maximum_speed_kn:
        raise ScheduleCalculationError(
            f"Vessel {vessel.vessel_type} speed {vessel.speed_kn} knots exceeds "
            f"its maximum {vessel.maximum_speed_kn} knots."
        )
    if route.service_stop_sequence[: len(route.departure_order)] != route.departure_order:
        raise ScheduleCalculationError(
            f"{route.route_code}: service stops do not begin with the departure order."
        )
    if not route.outbound_legs or not route.return_legs:
        raise ScheduleCalculationError(
            f"{route.route_code}: both outbound and return route legs are required."
        )
    if any(leg.route_code != route.route_code for leg in route.outbound_legs + route.return_legs):
        raise ScheduleCalculationError(
            f"{route.route_code}: route legs contain a different route code."
        )

    speed = float(vessel.speed_kn)
    outbound_sailing = sum(float(leg.distance_nm) / speed for leg in route.outbound_legs)
    return_sailing = sum(float(leg.distance_nm) / speed for leg in route.return_legs)
    round_trip_sailing = outbound_sailing + return_sailing
    one_way_handling = _handling_hours_by_port(
        vessel.vessel_type, route.departure_order, handling_times
    )
    return_stops = route.service_stop_sequence[len(route.departure_order) :]
    return_handling = _handling_hours_by_port(
        vessel.vessel_type, return_stops, handling_times
    )
    round_trip_handling = one_way_handling + return_handling
    cycle_time_days = (
        round_trip_sailing + round_trip_handling
    ) / HOURS_PER_DAY
    one_way_transit_days = (outbound_sailing + one_way_handling) / HOURS_PER_DAY
    vessels_required = math.ceil(
        cycle_time_days * frequency_round_trips_per_week / DAYS_PER_WEEK
    )
    return ScheduleResult(
        route_code=route.route_code,
        vessel_type=vessel.vessel_type,
        speed_kn=Knots(vessel.speed_kn),
        frequency_round_trips_per_week=frequency_round_trips_per_week,
        outbound_sailing_hours=Hours(outbound_sailing),
        return_sailing_hours=Hours(return_sailing),
        round_trip_sailing_hours=Hours(round_trip_sailing),
        one_way_handling_hours=Hours(one_way_handling),
        return_handling_hours=Hours(return_handling),
        round_trip_handling_hours=Hours(round_trip_handling),
        one_way_transit_days=Days(one_way_transit_days),
        cycle_time_days=Days(cycle_time_days),
        vessels_required=vessels_required,
    )


def calculate_snapshot_schedule(
    route: RouteAnalysis,
    snapshot: CalculationInputSnapshot,
    vessel_type: str,
    speed_kn: float,
    frequency_round_trips_per_week: int,
) -> ScheduleResult:
    """Resolve a processed vessel speed and handling records, then schedule."""
    matching = [
        vessel
        for vessel in snapshot.vessel_specifications
        if vessel.vessel_type == vessel_type and vessel.speed_kn == speed_kn
    ]
    if len(matching) != 1:
        raise ScheduleCalculationError(
            f"No unique processed vessel specification for {vessel_type} at {speed_kn} knots."
        )
    return calculate_route_schedule(
        route,
        matching[0],
        snapshot.port_handling_times,
        frequency_round_trips_per_week,
    )
