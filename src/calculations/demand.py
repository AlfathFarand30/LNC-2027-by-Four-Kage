"""Demand summaries over the validated origin-destination records."""

from __future__ import annotations

from src.calculations.models import (
    CalculationInputSnapshot,
    DemandRecord,
    DemandSummary,
    PortDemandSummary,
)
from src.calculations.units import TEU


class DemandCalculationError(ValueError):
    """Raised when OD records cannot form an unambiguous demand summary."""


def summarize_demand(records: tuple[DemandRecord, ...]) -> DemandSummary:
    """Aggregate each unique OD record once, retaining its original status."""
    seen_pairs: set[tuple[str, str]] = set()
    origins: list[str] = []
    destinations: list[str] = []
    for record in records:
        pair = (record.origin, record.destination)
        if pair in seen_pairs:
            raise DemandCalculationError(f"Duplicate demand record for OD pair {pair}.")
        if record.demand_teu_per_week < 0:
            raise DemandCalculationError(f"Negative demand found for OD pair {pair}.")
        seen_pairs.add(pair)
        if record.origin not in origins:
            origins.append(record.origin)
        if record.destination not in destinations:
            destinations.append(record.destination)

    if not records:
        raise DemandCalculationError("Cannot summarize an empty demand dataset.")

    by_origin = tuple(
        PortDemandSummary(
            port_code=origin,
            demand_teu_per_week=TEU(
                sum(
                    record.demand_teu_per_week
                    for record in records
                    if record.origin == origin
                )
            ),
        )
        for origin in origins
    )
    by_destination = tuple(
        PortDemandSummary(
            port_code=destination,
            demand_teu_per_week=TEU(
                sum(
                    record.demand_teu_per_week
                    for record in records
                    if record.destination == destination
                )
            ),
        )
        for destination in destinations
    )
    total = TEU(sum(record.demand_teu_per_week for record in records))
    return DemandSummary(
        records=records,
        total_teu_per_week=total,
        by_origin=by_origin,
        by_destination=by_destination,
        zero_demand_pairs=tuple(
            record for record in records if record.demand_teu_per_week == 0
        ),
    )


def calculate_demand(snapshot: CalculationInputSnapshot) -> DemandSummary:
    """Create the demand summary for one processed input snapshot."""
    return summarize_demand(snapshot.demand_records)
