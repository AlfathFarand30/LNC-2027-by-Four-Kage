"""Expand source route sequences into directed legs and distance summaries."""

from __future__ import annotations

import math
from collections import Counter

from src.calculations.models import (
    CalculationInputSnapshot,
    DistanceMatrix,
    PortVisitCount,
    RouteAnalysis,
    RouteDefinition,
    RouteLeg,
    RouteLegPhase,
)
from src.calculations.units import NauticalMiles


class RouteCalculationError(ValueError):
    """Raised when a route sequence is incomplete or inconsistent."""


def calculate_route_analysis(
    route: RouteDefinition,
    distance_matrix: DistanceMatrix,
) -> RouteAnalysis:
    """Expand one candidate's explicit pendulum sequence into directed legs."""
    departure = route.departure_order
    service_stops = route.visit_sequence_before_return
    full_sequence = route.full_round_trip_sequence
    if len(departure) < 2:
        raise RouteCalculationError(f"{route.route_code}: departure order needs at least two ports.")
    if len(service_stops) <= len(departure):
        raise RouteCalculationError(
            f"{route.route_code}: return leg sequence is missing its intermediate visit(s)."
        )
    if service_stops[: len(departure)] != departure:
        raise RouteCalculationError(
            f"{route.route_code}: visit sequence does not begin with the departure order."
        )
    if full_sequence != service_stops + (route.return_to_origin,):
        raise RouteCalculationError(
            f"{route.route_code}: full sequence does not match source visit and return fields."
        )
    if len(full_sequence) < 3 or full_sequence[0] != full_sequence[-1]:
        raise RouteCalculationError(
            f"{route.route_code}: full round-trip sequence must return to its origin."
        )

    outbound_leg_count = len(departure) - 1
    legs: list[RouteLeg] = []
    for index, (origin, destination) in enumerate(
        zip(full_sequence, full_sequence[1:]), start=1
    ):
        try:
            distance = distance_matrix.distance_nm(origin, destination)
        except KeyError as error:
            raise RouteCalculationError(
                f"{route.route_code}: route leg {origin}->{destination} uses an unknown port."
            ) from error
        if not math.isfinite(distance) or distance < 0:
            raise RouteCalculationError(
                f"{route.route_code}: invalid distance for leg {origin}->{destination}: {distance}."
            )
        phase = (
            RouteLegPhase.OUTBOUND
            if index <= outbound_leg_count
            else RouteLegPhase.RETURN
        )
        legs.append(
            RouteLeg(
                route_code=route.route_code,
                sequence_number=index,
                origin=origin,
                destination=destination,
                phase=phase,
                distance_nm=NauticalMiles(distance),
            )
        )

    outbound_legs = tuple(leg for leg in legs if leg.phase is RouteLegPhase.OUTBOUND)
    return_legs = tuple(leg for leg in legs if leg.phase is RouteLegPhase.RETURN)
    if not outbound_legs or not return_legs:
        raise RouteCalculationError(f"{route.route_code}: outbound and return legs are both required.")
    outbound_distance = sum(leg.distance_nm for leg in outbound_legs)
    return_distance = sum(leg.distance_nm for leg in return_legs)
    visits = Counter(service_stops)
    visit_counts = tuple(
        PortVisitCount(port_code=port, visits_per_round_trip=count)
        for port, count in visits.items()
    )
    return RouteAnalysis(
        route_code=route.route_code,
        route_name=route.route_name,
        departure_order=departure,
        service_stop_sequence=service_stops,
        full_round_trip_sequence=full_sequence,
        outbound_legs=outbound_legs,
        return_legs=return_legs,
        outbound_distance_nm=NauticalMiles(outbound_distance),
        return_distance_nm=NauticalMiles(return_distance),
        round_trip_distance_nm=NauticalMiles(outbound_distance + return_distance),
        port_visits=visit_counts,
    )


def calculate_candidate_routes(snapshot: CalculationInputSnapshot) -> tuple[RouteAnalysis, ...]:
    """Analyze the eight candidate routes in their source order."""
    return tuple(
        calculate_route_analysis(route, snapshot.distance_matrix)
        for route in snapshot.candidate_routes
    )


def calculate_baseline_routes(snapshot: CalculationInputSnapshot) -> tuple[RouteAnalysis, ...]:
    """Analyze baselines using their matching candidate's documented full itinerary.

    The baseline CSV stores the outbound port sequence only. Matching it to the
    same-code candidate route avoids inventing a return path or assuming a
    generic pendulum pattern.
    """
    candidates = {route.route_code: route for route in snapshot.candidate_routes}
    analyses: list[RouteAnalysis] = []
    for baseline in snapshot.baseline_routes:
        candidate = candidates.get(baseline.route_code)
        if candidate is None:
            raise RouteCalculationError(
                f"{baseline.route_code}: no candidate route defines the baseline return sequence."
            )
        if baseline.port_sequence != candidate.departure_order:
            raise RouteCalculationError(
                f"{baseline.route_code}: baseline port sequence differs from its candidate "
                "departure order; return sequence cannot be safely resolved."
            )
        analyses.append(calculate_route_analysis(candidate, snapshot.distance_matrix))
    return tuple(analyses)