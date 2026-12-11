"""Directed service-leg and transfer-yard capacity accounting."""

from __future__ import annotations

import math
from collections import defaultdict

from src.calculations.models import (
    CapacityReport,
    CapacityViolation,
    CargoAllocationReport,
    DirectedLegLoad,
    ServiceLeg,
    ServiceLegLoad,
    TransferYardLoad,
)
from src.calculations.units import TEU


_TOLERANCE = 1e-8


class CapacityCalculationError(ValueError):
    """Raised when cargo flows cannot be reconciled to active service legs."""


class CapacityConstraintError(ValueError):
    """Raised when an allocated load exceeds a slot or transfer-yard limit."""


def calculate_capacity_report(
    cargo: CargoAllocationReport,
    max_slot_utilization_fraction: float | None = None,
) -> CapacityReport:
    """Aggregate OD flows by directed leg and compute distance-weighted utilization.

    Each route-leg occurrence is a distinct capacity resource. Directed
    origin/destination rows then aggregate only the services that actually
    operate that direction; return-direction legs remain separate resources.
    """
    utilization_limit = (
        cargo.max_slot_utilization_fraction
        if max_slot_utilization_fraction is None
        else max_slot_utilization_fraction
    )
    if not math.isfinite(utilization_limit) or not 0 < utilization_limit <= 1:
        raise CapacityCalculationError("Maximum slot utilization must be in (0, 1].")

    services = {service.service_id: service for service in cargo.services}
    if len(services) != len(cargo.services):
        raise CapacityCalculationError("Cargo report contains duplicate service identifiers.")
    service_legs: dict[tuple[str, int], ServiceLeg] = {}
    for service in cargo.services:
        if service.frequency_round_trips_per_week <= 0 or service.capacity_teu <= 0:
            raise CapacityCalculationError(
                f"{service.service_id}: capacity and frequency must be positive."
            )
        for leg in service.legs:
            key = (leg.service_id, leg.sequence_number)
            if key in service_legs:
                raise CapacityCalculationError(f"Duplicate service-leg key {key!r}.")
            if (
                leg.service_id != service.service_id
                or leg.nominal_capacity_teu != service.capacity_teu
                or leg.frequency_round_trips_per_week
                != service.frequency_round_trips_per_week
            ):
                raise CapacityCalculationError(
                    f"{service.service_id}: service-leg capacity metadata is inconsistent."
                )
            service_legs[key] = leg

    loads: dict[tuple[str, int], float] = defaultdict(float)
    yard_loads: dict[str, float] = defaultdict(float)
    allowed_yards = {port.port_code: port for port in cargo.transfer_ports}
    for allocation in cargo.od_allocations:
        for flow in allocation.path_flows:
            amount = float(flow.allocated_teu_per_week)
            path = flow.path
            if (
                len(path.port_sequence) != len(path.service_legs) + 1
                or not path.service_legs
                or path.port_sequence[0] != allocation.origin
                or path.port_sequence[-1] != allocation.destination
            ):
                raise CapacityCalculationError(
                    f"Invalid path structure for {allocation.origin}/{allocation.destination}."
                )
            previous_service: str | None = None
            actual_transfers: list[str] = []
            for index, leg in enumerate(path.service_legs):
                key = (leg.service_id, leg.sequence_number)
                if service_legs.get(key) != leg:
                    raise CapacityCalculationError(
                        f"Cargo path uses inactive service leg {key!r}."
                    )
                if (
                    leg.origin != path.port_sequence[index]
                    or leg.destination != path.port_sequence[index + 1]
                ):
                    raise CapacityCalculationError(
                        f"Discontinuous path on {leg.origin}->{leg.destination}."
                    )
                if previous_service is not None and leg.service_id != previous_service:
                    if leg.origin not in allowed_yards:
                        raise CapacityCalculationError(
                            f"Transfer at {leg.origin} is not permitted by the active yard data."
                        )
                    actual_transfers.append(leg.origin)
                    yard_loads[leg.origin] += amount
                previous_service = leg.service_id
                loads[key] += amount
            if tuple(actual_transfers) != path.transshipment_ports:
                raise CapacityCalculationError(
                    f"Transfer events differ from route changes for "
                    f"{allocation.origin}/{allocation.destination}."
                )

    service_load_rows: list[ServiceLegLoad] = []
    violations: list[CapacityViolation] = []
    grouped: dict[tuple[str, str], list[ServiceLegLoad]] = defaultdict(list)
    distance_weighted_load = 0.0
    distance_weighted_capacity = 0.0
    total_nominal_capacity = 0.0
    total_allowable_capacity = 0.0

    for service in cargo.services:
        for leg in service.legs:
            key = (leg.service_id, leg.sequence_number)
            load = loads[key]
            nominal_capacity = (
                float(leg.nominal_capacity_teu)
                * leg.frequency_round_trips_per_week
            )
            allowable_capacity = nominal_capacity * utilization_limit
            if nominal_capacity <= 0:
                raise CapacityCalculationError(f"{key!r}: nominal weekly capacity must be positive.")
            utilization = load / nominal_capacity
            within = load <= allowable_capacity + _TOLERANCE
            row = ServiceLegLoad(
                service_id=leg.service_id,
                route_code=leg.route_code,
                sequence_number=leg.sequence_number,
                origin=leg.origin,
                destination=leg.destination,
                load_teu_per_week=TEU(load),
                nominal_capacity_teu_per_week=TEU(nominal_capacity),
                allowable_capacity_teu_per_week=TEU(allowable_capacity),
                utilization_of_nominal_capacity=utilization,
                within_allowable_capacity=within,
            )
            service_load_rows.append(row)
            grouped[(leg.origin, leg.destination)].append(row)
            total_nominal_capacity += nominal_capacity
            total_allowable_capacity += allowable_capacity
            distance_weighted_load += load * float(leg.distance_nm)
            distance_weighted_capacity += nominal_capacity * float(leg.distance_nm)
            if not within:
                violations.append(
                    CapacityViolation(
                        resource_type="service_leg",
                        resource_id=(
                            f"{leg.service_id}:{leg.sequence_number} "
                            f"{leg.origin}->{leg.destination}"
                        ),
                        load_teu_per_week=TEU(load),
                        limit_teu_per_week=TEU(allowable_capacity),
                        excess_teu_per_week=TEU(load - allowable_capacity),
                    )
                )

    directed_rows: list[DirectedLegLoad] = []
    for (origin, destination), service_rows in grouped.items():
        load = sum(row.load_teu_per_week for row in service_rows)
        nominal_capacity = sum(
            row.nominal_capacity_teu_per_week for row in service_rows
        )
        allowable_capacity = sum(
            row.allowable_capacity_teu_per_week for row in service_rows
        )
        utilization = load / nominal_capacity if nominal_capacity else 0.0
        within = load <= allowable_capacity + _TOLERANCE
        directed_rows.append(
            DirectedLegLoad(
                origin=origin,
                destination=destination,
                load_teu_per_week=TEU(load),
                nominal_capacity_teu_per_week=TEU(nominal_capacity),
                allowable_capacity_teu_per_week=TEU(allowable_capacity),
                utilization_of_nominal_capacity=utilization,
                service_ids=tuple(dict.fromkeys(row.service_id for row in service_rows)),
                within_allowable_capacity=within,
            )
        )
        if not within:
            violations.append(
                CapacityViolation(
                    resource_type="directed_leg",
                    resource_id=f"{origin}->{destination}",
                    load_teu_per_week=TEU(load),
                    limit_teu_per_week=TEU(allowable_capacity),
                    excess_teu_per_week=TEU(load - allowable_capacity),
                )
            )

    yard_rows: list[TransferYardLoad] = []
    for port in cargo.transfer_ports:
        if not port.transshipment_allowed or port.transshipment_capacity_teu_per_week is None:
            raise CapacityCalculationError(
                f"{port.port_code}: transfer yard requires permission and a capacity value."
            )
        load = yard_loads[port.port_code]
        limit = float(port.transshipment_capacity_teu_per_week)
        within = load <= limit + _TOLERANCE
        yard_rows.append(
            TransferYardLoad(
                port_code=port.port_code,
                transferred_teu_per_week=TEU(load),
                capacity_teu_per_week=TEU(limit),
                within_capacity=within,
            )
        )
        if not within:
            violations.append(
                CapacityViolation(
                    resource_type="transfer_yard",
                    resource_id=port.port_code,
                    load_teu_per_week=TEU(load),
                    limit_teu_per_week=TEU(limit),
                    excess_teu_per_week=TEU(load - limit),
                )
            )

    network_utilization = (
        distance_weighted_load / distance_weighted_capacity
        if distance_weighted_capacity
        else 0.0
    )
    return CapacityReport(
        service_leg_loads=tuple(service_load_rows),
        directed_leg_loads=tuple(directed_rows),
        transfer_yard_loads=tuple(yard_rows),
        violations=tuple(violations),
        total_demand_teu_per_week=cargo.total_demand_teu_per_week,
        total_allocated_teu_per_week=cargo.total_allocated_teu_per_week,
        total_nominal_leg_capacity_teu_per_week=TEU(total_nominal_capacity),
        total_allowable_leg_capacity_teu_per_week=TEU(total_allowable_capacity),
        distance_weighted_load_teu_nm_per_week=distance_weighted_load,
        distance_weighted_nominal_capacity_teu_nm_per_week=distance_weighted_capacity,
        network_slot_utilization=network_utilization,
    )


def validate_capacity_constraints(report: CapacityReport) -> None:
    """Raise if any service leg, directed leg, or transfer yard is over capacity."""
    if report.violations:
        first = report.violations[0]
        raise CapacityConstraintError(
            f"{first.resource_type} {first.resource_id} exceeds capacity by "
            f"{first.excess_teu_per_week} TEU/week."
        )
