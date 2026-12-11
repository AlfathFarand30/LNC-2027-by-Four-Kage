"""Path identification and transparent, capacity-constrained cargo allocation."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

from src.calculations.models import (
    AllocationNetworkScope,
    CalculationInputSnapshot,
    CargoAllocationPolicy,
    CargoAllocationReason,
    CargoAllocationReport,
    CargoAllocationStatus,
    CargoPath,
    DemandRecord,
    ODCargoAllocation,
    ODPathFlow,
    PortInfo,
    RouteAnalysis,
    RouteService,
    ScheduleResult,
    ServiceLeg,
    TariffRecord,
    TariffStatus,
    TransshipmentSurchargeBasis,
)
from src.calculations.vessel_calculator import (
    VesselCompatibilityError,
    validate_route_vessel_compatibility,
)
from src.calculations.units import NauticalMiles, RupiahMillion, TEU


_TOLERANCE = 1e-8


class CargoCalculationError(ValueError):
    """Raised when a path or cargo allocation input is invalid."""


def build_route_services(
    snapshot: CalculationInputSnapshot,
    routes: Sequence[RouteAnalysis],
    schedules: Sequence[ScheduleResult],
    policy: CargoAllocationPolicy | None = None,
) -> tuple[RouteService, ...]:
    """Build active, capacity-bearing services from calculated schedules."""
    allocation_policy = policy or CargoAllocationPolicy()
    route_by_code = {route.route_code: route for route in routes}
    schedule_by_code = {schedule.route_code: schedule for schedule in schedules}
    if len(route_by_code) != len(routes) or len(schedule_by_code) != len(schedules):
        raise CargoCalculationError("Route analyses and schedules must have unique route codes.")
    if set(route_by_code) != set(schedule_by_code):
        raise CargoCalculationError("Every active route must have exactly one schedule.")

    services: list[RouteService] = []
    for route in routes:
        schedule = schedule_by_code[route.route_code]
        if allocation_policy.maximum_one_way_transit_days is not None:
            maximum = allocation_policy.maximum_one_way_transit_days
            if maximum <= 0 or not math.isfinite(maximum):
                raise CargoCalculationError("Maximum transit time must be positive and finite.")
            if schedule.one_way_transit_days > maximum + _TOLERANCE:
                raise CargoCalculationError(
                    f"{route.route_code}: one-way transit time "
                    f"{schedule.one_way_transit_days:.6f} days exceeds {maximum} days."
                )
        try:
            validate_route_vessel_compatibility(
                route, schedule.vessel_type, snapshot.port_handling_times
            )
        except VesselCompatibilityError as error:
            raise CargoCalculationError(str(error)) from error
        matching_vessels = [
            vessel
            for vessel in snapshot.vessel_specifications
            if vessel.vessel_type == schedule.vessel_type
            and vessel.speed_kn == schedule.speed_kn
        ]
        if len(matching_vessels) != 1:
            raise CargoCalculationError(
                f"{route.route_code}: no unique vessel specification for "
                f"{schedule.vessel_type} at {schedule.speed_kn} knots."
            )
        if schedule.frequency_round_trips_per_week <= 0:
            raise CargoCalculationError(f"{route.route_code}: service frequency must be positive.")
        vessel = matching_vessels[0]
        route_legs = tuple(
            sorted(route.outbound_legs + route.return_legs, key=lambda leg: leg.sequence_number)
        )
        service_legs = tuple(
            ServiceLeg(
                service_id=route.route_code,
                route_code=route.route_code,
                sequence_number=leg.sequence_number,
                origin=leg.origin,
                destination=leg.destination,
                distance_nm=leg.distance_nm,
                nominal_capacity_teu=vessel.capacity_teu,
                frequency_round_trips_per_week=schedule.frequency_round_trips_per_week,
            )
            for leg in route_legs
        )
        services.append(
            RouteService(
                service_id=route.route_code,
                route_code=route.route_code,
                vessel_type=schedule.vessel_type,
                capacity_teu=vessel.capacity_teu,
                frequency_round_trips_per_week=schedule.frequency_round_trips_per_week,
                legs=service_legs,
            )
        )
    return tuple(services)


def _validate_services(services: Sequence[RouteService], ports: dict[str, PortInfo]) -> None:
    service_ids: set[str] = set()
    leg_keys: set[tuple[str, int]] = set()
    for service in services:
        if not service.service_id or service.service_id in service_ids:
            raise CargoCalculationError(f"Duplicate or empty service id {service.service_id!r}.")
        service_ids.add(service.service_id)
        if (
            service.frequency_round_trips_per_week <= 0
            or not math.isfinite(service.capacity_teu)
            or service.capacity_teu <= 0
        ):
            raise CargoCalculationError(
                f"{service.service_id}: capacity and frequency must be positive."
            )
        if not service.legs:
            raise CargoCalculationError(f"{service.service_id}: service has no directed legs.")
        for index, leg in enumerate(service.legs):
            key = (leg.service_id, leg.sequence_number)
            if key in leg_keys:
                raise CargoCalculationError(f"Duplicate service-leg key {key!r}.")
            leg_keys.add(key)
            if (
                leg.service_id != service.service_id
                or leg.route_code != service.route_code
                or leg.nominal_capacity_teu != service.capacity_teu
                or leg.frequency_round_trips_per_week
                != service.frequency_round_trips_per_week
            ):
                raise CargoCalculationError(
                    f"{service.service_id}: service-leg attributes disagree with its service."
                )
            if leg.origin not in ports or leg.destination not in ports:
                raise CargoCalculationError(
                    f"{service.service_id}: leg {leg.origin}->{leg.destination} uses an unknown port."
                )
            if not math.isfinite(leg.distance_nm) or leg.distance_nm < 0:
                raise CargoCalculationError(
                    f"{service.service_id}: invalid distance on {leg.origin}->{leg.destination}."
                )
            if index and service.legs[index - 1].destination != leg.origin:
                raise CargoCalculationError(
                    f"{service.service_id}: route legs are not continuous at "
                    f"{service.legs[index - 1].destination}/{leg.origin}."
                )
            if leg.sequence_number != index + 1:
                raise CargoCalculationError(
                    f"{service.service_id}: leg sequence numbers must be contiguous from 1."
                )


def _validate_network_scope(
    network_scope: AllocationNetworkScope,
    services: Sequence[RouteService],
) -> None:
    route_codes = tuple(service.route_code for service in services)
    if network_scope is AllocationNetworkScope.BASELINE:
        if set(route_codes) != {"R1", "R7"} or len(route_codes) != 2:
            raise CargoCalculationError(
                "BASELINE scope requires exactly one active service for each of R1 and R7."
            )
    elif network_scope is AllocationNetworkScope.CANDIDATE:
        known_routes = {f"R{number}" for number in range(1, 9)}
        unknown = set(route_codes) - known_routes
        if unknown:
            raise CargoCalculationError(
                f"CANDIDATE scope contains unknown route code(s): {', '.join(sorted(unknown))}."
            )


def _path_capacity_remaining(
    path: CargoPath,
    remaining_service_capacity: dict[tuple[str, int], float],
    remaining_yard_capacity: dict[str, float],
) -> float:
    capacities = [
        remaining_service_capacity[(leg.service_id, leg.sequence_number)]
        for leg in path.service_legs
    ]
    capacities.extend(remaining_yard_capacity[code] for code in path.transshipment_ports)
    return min(capacities, default=0.0)


def _capacity_reasons(
    path: CargoPath,
    remaining_service_capacity: dict[tuple[str, int], float],
    remaining_yard_capacity: dict[str, float],
    unserved: float,
) -> set[CargoAllocationReason]:
    resources = [
        (
            remaining_service_capacity[(leg.service_id, leg.sequence_number)],
            CargoAllocationReason.VESSEL_CAPACITY_LIMIT,
        )
        for leg in path.service_legs
    ]
    resources.extend(
        (remaining_yard_capacity[code], CargoAllocationReason.TRANSFER_YARD_LIMIT)
        for code in path.transshipment_ports
    )
    if not resources:
        return set()
    available = min(capacity for capacity, _ in resources)
    if available >= unserved - _TOLERANCE:
        return set()
    return {
        reason
        for capacity, reason in resources
        if capacity <= available + _TOLERANCE
    }


def _enumerate_paths(
    origin: str,
    destination: str,
    services: Sequence[RouteService],
    transfer_ports: dict[str, PortInfo],
    tariff: float,
    ports: dict[str, PortInfo],
    surcharge_per_teu: float,
    policy: CargoAllocationPolicy,
) -> tuple[CargoPath, ...]:
    outgoing: dict[str, list[ServiceLeg]] = defaultdict(list)
    next_leg: dict[tuple[str, int], ServiceLeg] = {}
    for service in services:
        for leg in service.legs:
            outgoing[leg.origin].append(leg)
            next_leg[(leg.service_id, leg.sequence_number)] = leg
    for edges in outgoing.values():
        edges.sort(key=lambda leg: (leg.service_id, leg.sequence_number))

    discovered: dict[tuple[tuple[str, int], ...], CargoPath] = {}

    def save_path(legs: tuple[ServiceLeg, ...], transfers: tuple[str, ...]) -> None:
        path_sequence = (origin,) + tuple(leg.destination for leg in legs)
        endpoint_cost = (
            ports[origin].handling_cost_million_idr_per_teu_per_move
            + ports[destination].handling_cost_million_idr_per_teu_per_move
        )
        transfer_handling_cost = sum(
            2.0 * ports[port_code].handling_cost_million_idr_per_teu_per_move
            for port_code in transfers
        )
        if transfers:
            event_multiplier = (
                1
                if policy.transshipment_surcharge_basis
                is TransshipmentSurchargeBasis.PER_SHIPMENT
                else len(transfers)
            )
            surcharge = surcharge_per_teu * event_multiplier
        else:
            surcharge = 0.0
        handling_cost = float(endpoint_cost + transfer_handling_cost)
        margin = tariff - handling_cost - surcharge
        path = CargoPath(
            port_sequence=path_sequence,
            route_codes=tuple(dict.fromkeys(leg.route_code for leg in legs)),
            service_legs=legs,
            transshipment_ports=transfers,
            distance_nm=NauticalMiles(sum(leg.distance_nm for leg in legs)),
            handling_moves=2 + 2 * len(transfers),
            handling_cost_million_idr_per_teu=RupiahMillion(handling_cost),
            transshipment_surcharge_million_idr_per_teu=RupiahMillion(surcharge),
            margin_million_idr_per_teu=RupiahMillion(margin),
        )
        key = tuple((leg.service_id, leg.sequence_number) for leg in legs)
        discovered.setdefault(key, path)

    def visit(
        current_port: str,
        previous_service: str | None,
        previous_sequence: int | None,
        legs: tuple[ServiceLeg, ...],
        transfers: tuple[str, ...],
        visited_ports: frozenset[str],
    ) -> None:
        if current_port == destination and legs:
            save_path(legs, transfers)
            return

        candidates: list[ServiceLeg] = []
        if previous_service is None:
            candidates.extend(outgoing.get(current_port, ()))
        else:
            if previous_sequence is None:
                raise CargoCalculationError("Service state is missing its previous leg sequence.")
            continuing = next_leg.get((previous_service, previous_sequence + 1))
            if continuing is not None and continuing.origin == current_port:
                candidates.append(continuing)
            if current_port in transfer_ports:
                candidates.extend(
                    edge
                    for edge in outgoing.get(current_port, ())
                    if edge.service_id != previous_service
                )

        for edge in candidates:
            if edge.destination in visited_ports:
                continue
            is_transfer = previous_service is not None and edge.service_id != previous_service
            next_transfers = transfers + ((current_port,) if is_transfer else ())
            visit(
                edge.destination,
                edge.service_id,
                edge.sequence_number,
                legs + (edge,),
                next_transfers,
                visited_ports | {edge.destination},
            )

    visit(origin, None, None, (), (), frozenset({origin}))
    return tuple(discovered.values())


def allocate_cargo(
    demand_records: Sequence[DemandRecord],
    tariff_records: Sequence[TariffRecord],
    services: Sequence[RouteService],
    port_records: Sequence[PortInfo],
    transshipment_surcharge_million_idr_per_teu: float,
    max_slot_utilization_fraction: float = 0.95,
    policy: CargoAllocationPolicy | None = None,
    network_scope: AllocationNetworkScope = AllocationNetworkScope.CUSTOM,
) -> CargoAllocationReport:
    """Allocate positive-margin OD flows over active service paths.

    This is a deterministic highest-unit-margin-first greedy allocator, not a
    network optimizer. Each path consumes capacity on its actual route-leg
    occurrences and transfer-yard capacity at every vessel change.
    """
    allocation_policy = policy or CargoAllocationPolicy()
    if (
        not math.isfinite(max_slot_utilization_fraction)
        or not 0 < max_slot_utilization_fraction <= 1
    ):
        raise CargoCalculationError("Maximum slot utilization must be in (0, 1].")
    if (
        not math.isfinite(transshipment_surcharge_million_idr_per_teu)
        or transshipment_surcharge_million_idr_per_teu < 0
    ):
        raise CargoCalculationError("Transshipment surcharge must be finite and non-negative.")
    if allocation_policy.maximum_one_way_transit_days is not None and (
        allocation_policy.maximum_one_way_transit_days <= 0
        or not math.isfinite(allocation_policy.maximum_one_way_transit_days)
    ):
        raise CargoCalculationError("Maximum transit time must be positive and finite.")

    ports = {port.port_code: port for port in port_records}
    if len(ports) != len(port_records):
        raise CargoCalculationError("Port records contain duplicate port codes.")
    tariff_by_pair = {(record.origin, record.destination): record for record in tariff_records}
    if len(tariff_by_pair) != len(tariff_records):
        raise CargoCalculationError("Tariff records contain duplicate OD pairs.")
    demand_pairs = {(record.origin, record.destination) for record in demand_records}
    if len(demand_pairs) != len(demand_records):
        raise CargoCalculationError("Demand records contain duplicate OD pairs.")
    if set(tariff_by_pair) != demand_pairs:
        raise CargoCalculationError("Tariff and demand OD pairs do not match.")
    for record in demand_records:
        if record.origin not in ports or record.destination not in ports:
            raise CargoCalculationError(
                f"Demand pair {record.origin}/{record.destination} uses an unknown port."
            )
        if not math.isfinite(record.demand_teu_per_week) or record.demand_teu_per_week < 0:
            raise CargoCalculationError(
                f"Invalid demand for {record.origin}/{record.destination}."
            )
        tariff = tariff_by_pair[(record.origin, record.destination)]
        if tariff.status is TariffStatus.UNDEFINED and tariff.amount_million_idr_per_teu is not None:
            raise CargoCalculationError(
                f"UNDEFINED tariff for {record.origin}/{record.destination} has a numeric value."
            )
        if tariff.status is TariffStatus.DEFINED and tariff.amount_million_idr_per_teu is None:
            raise CargoCalculationError(
                f"Defined tariff for {record.origin}/{record.destination} has no value."
            )

    _validate_services(services, ports)
    _validate_network_scope(network_scope, services)
    transfer_ports = {
        port.port_code: port
        for port in port_records
        if port.transshipment_allowed
        and port.transshipment_capacity_teu_per_week is not None
        and port.transshipment_capacity_teu_per_week > 0
    }
    remaining_service_capacity = {
        (leg.service_id, leg.sequence_number): (
            float(leg.nominal_capacity_teu)
            * leg.frequency_round_trips_per_week
            * max_slot_utilization_fraction
        )
        for service in services
        for leg in service.legs
    }
    remaining_yard_capacity = {
        code: float(port.transshipment_capacity_teu_per_week)
        for code, port in transfer_ports.items()
        if port.transshipment_capacity_teu_per_week is not None
    }

    options_by_pair: dict[tuple[str, str], tuple[CargoPath, ...]] = {}
    for demand in demand_records:
        pair = (demand.origin, demand.destination)
        tariff = tariff_by_pair[pair]
        if (
            demand.demand_teu_per_week == 0
            or tariff.status is TariffStatus.UNDEFINED
            or demand.origin == demand.destination
        ):
            options_by_pair[pair] = ()
            continue
        if tariff.amount_million_idr_per_teu is None:
            raise CargoCalculationError(
                f"Missing numerical tariff for {demand.origin}/{demand.destination}."
            )
        options = _enumerate_paths(
            demand.origin,
            demand.destination,
            services,
            transfer_ports,
            float(tariff.amount_million_idr_per_teu),
            ports,
            transshipment_surcharge_million_idr_per_teu,
            allocation_policy,
        )
        options_by_pair[pair] = tuple(
            sorted(
                options,
                key=lambda path: (
                    -path.margin_million_idr_per_teu,
                    path.distance_nm,
                    path.port_sequence,
                    tuple(
                        (leg.service_id, leg.sequence_number)
                        for leg in path.service_legs
                    ),
                ),
            )
        )

    remaining_demand = {
        (record.origin, record.destination): float(record.demand_teu_per_week)
        for record in demand_records
    }
    path_flows: dict[tuple[str, str], list[ODPathFlow]] = {
        pair: [] for pair in demand_pairs
    }
    ranked_options = sorted(
        (
            (pair, path)
            for pair, options in options_by_pair.items()
            for path in options
        ),
        key=lambda item: (
            -item[1].margin_million_idr_per_teu,
            item[1].distance_nm,
            item[0][0],
            item[0][1],
            item[1].port_sequence,
            tuple((leg.service_id, leg.sequence_number) for leg in item[1].service_legs),
        ),
    )
    for pair, path in ranked_options:
        if path.margin_million_idr_per_teu < 0 or (
            path.margin_million_idr_per_teu == 0
            and not allocation_policy.carry_zero_margin_cargo
        ):
            continue
        demand_left = remaining_demand[pair]
        if demand_left <= _TOLERANCE:
            continue
        available = demand_left
        for leg in path.service_legs:
            key = (leg.service_id, leg.sequence_number)
            available = min(available, remaining_service_capacity[key])
        for port_code in path.transshipment_ports:
            available = min(available, remaining_yard_capacity[port_code])
        if available <= _TOLERANCE:
            continue
        for leg in path.service_legs:
            remaining_service_capacity[(leg.service_id, leg.sequence_number)] -= available
        for port_code in path.transshipment_ports:
            remaining_yard_capacity[port_code] -= available
        remaining_demand[pair] -= available
        path_flows[pair].append(
            ODPathFlow(path=path, allocated_teu_per_week=TEU(available))
        )

    od_results: list[ODCargoAllocation] = []
    for record in demand_records:
        pair = (record.origin, record.destination)
        allocated = sum(flow.allocated_teu_per_week for flow in path_flows[pair])
        unserved = max(0.0, float(record.demand_teu_per_week) - allocated)
        reasons: set[CargoAllocationReason] = set()
        options = options_by_pair[pair]
        eligible_options = tuple(
            path
            for path in options
            if path.margin_million_idr_per_teu > 0
            or (
                allocation_policy.carry_zero_margin_cargo
                and path.margin_million_idr_per_teu == 0
            )
        )
        ineligible_paths_with_capacity = any(
            path.margin_million_idr_per_teu < 0
            or (
                path.margin_million_idr_per_teu == 0
                and not allocation_policy.carry_zero_margin_cargo
            )
            for path in options
            if _path_capacity_remaining(
                path, remaining_service_capacity, remaining_yard_capacity
            )
            > _TOLERANCE
        )
        if record.demand_teu_per_week == 0:
            status = CargoAllocationStatus.ZERO_DEMAND
        elif tariff_by_pair[pair].status is TariffStatus.UNDEFINED:
            status = CargoAllocationStatus.UNDEFINED_TARIFF
            reasons.add(CargoAllocationReason.TARIFF_UNDEFINED)
        elif unserved <= _TOLERANCE:
            status = CargoAllocationStatus.FULLY_SERVED
            unserved = 0.0
        elif not options:
            tariff_amount = tariff_by_pair[pair].amount_million_idr_per_teu
            if tariff_amount is None:
                raise CargoCalculationError(
                    f"Missing numerical tariff for {record.origin}/{record.destination}."
                )
            structural_paths = _enumerate_paths(
                record.origin,
                record.destination,
                services,
                ports,
                float(tariff_amount),
                ports,
                transshipment_surcharge_million_idr_per_teu,
                allocation_policy,
            )
            if structural_paths:
                status = CargoAllocationStatus.UNSERVED_ROUTE_CONSTRAINT
                reasons.add(CargoAllocationReason.ROUTE_CONSTRAINT)
            else:
                status = CargoAllocationStatus.UNSERVED_NO_PATH
                reasons.add(CargoAllocationReason.NO_ACTIVE_PATH)
        elif not eligible_options:
            status = CargoAllocationStatus.UNSERVED_NONPOSITIVE_MARGIN
            reasons.add(CargoAllocationReason.NONPOSITIVE_MARGIN)
        else:
            for path in eligible_options:
                reasons.update(
                    _capacity_reasons(
                        path, remaining_service_capacity, remaining_yard_capacity, unserved
                    )
                )
            margin_blocked = ineligible_paths_with_capacity
            if margin_blocked:
                reasons.add(CargoAllocationReason.NONPOSITIVE_MARGIN)
            capacity_blocked = bool(
                reasons
                & {
                    CargoAllocationReason.VESSEL_CAPACITY_LIMIT,
                    CargoAllocationReason.TRANSFER_YARD_LIMIT,
                }
            )
            if allocated > _TOLERANCE:
                limiting_reasons = reasons & {
                    CargoAllocationReason.NONPOSITIVE_MARGIN,
                    CargoAllocationReason.VESSEL_CAPACITY_LIMIT,
                    CargoAllocationReason.TRANSFER_YARD_LIMIT,
                }
                if len(limiting_reasons) > 1:
                    status = CargoAllocationStatus.PARTIALLY_SERVED_MIXED
                elif capacity_blocked:
                    status = CargoAllocationStatus.PARTIALLY_SERVED_CAPACITY
                elif margin_blocked:
                    status = CargoAllocationStatus.PARTIALLY_SERVED_MARGIN
                else:
                    raise CargoCalculationError(
                        f"Unable to classify residual demand for {record.origin}/{record.destination}."
                    )
            elif capacity_blocked:
                status = CargoAllocationStatus.UNSERVED_CAPACITY
            else:
                raise CargoCalculationError(
                    f"Positive-margin paths exist but no cargo was allocated for "
                    f"{record.origin}/{record.destination}."
                )
        od_results.append(
            ODCargoAllocation(
                origin=record.origin,
                destination=record.destination,
                original_demand_teu_per_week=record.demand_teu_per_week,
                allocated_demand_teu_per_week=TEU(allocated),
                unserved_demand_teu_per_week=TEU(unserved),
                path_flows=tuple(path_flows[pair]),
                status=status,
                reason_codes=tuple(sorted(reasons, key=lambda reason: reason.value)),
            )
        )

    total_demand = sum(result.original_demand_teu_per_week for result in od_results)
    total_allocated = sum(result.allocated_demand_teu_per_week for result in od_results)
    total_unserved = sum(result.unserved_demand_teu_per_week for result in od_results)
    report = CargoAllocationReport(
        od_allocations=tuple(od_results),
        services=tuple(services),
        transfer_ports=tuple(transfer_ports.values()),
        total_demand_teu_per_week=TEU(total_demand),
        total_allocated_teu_per_week=TEU(total_allocated),
        total_unserved_teu_per_week=TEU(total_unserved),
        max_slot_utilization_fraction=max_slot_utilization_fraction,
        transshipment_surcharge_basis=allocation_policy.transshipment_surcharge_basis,
        network_scope=network_scope,
    )
    validate_cargo_allocation(report)
    return report


def allocate_snapshot_cargo(
    snapshot: CalculationInputSnapshot,
    routes: Sequence[RouteAnalysis],
    schedules: Sequence[ScheduleResult],
    policy: CargoAllocationPolicy | None = None,
    network_scope: AllocationNetworkScope = AllocationNetworkScope.CUSTOM,
) -> CargoAllocationReport:
    """Allocate all processed OD demand over the supplied active services."""
    allocation_policy = policy or CargoAllocationPolicy()
    services = build_route_services(snapshot, routes, schedules, allocation_policy)
    return allocate_cargo(
        snapshot.demand_records,
        snapshot.tariff_records,
        services,
        snapshot.ports,
        snapshot.financial_parameters.transshipment_surcharge.normalized_value,
        snapshot.operational_configuration.maximum_slot_utilization_fraction,
        allocation_policy,
        network_scope,
    )


def validate_cargo_allocation(report: CargoAllocationReport) -> None:
    """Check OD conservation, path continuity, transfer eligibility, and leg limits."""
    ports = {port.port_code: port for port in report.transfer_ports}
    service_legs = {
        (leg.service_id, leg.sequence_number): leg
        for service in report.services
        for leg in service.legs
    }
    seen_pairs: set[tuple[str, str]] = set()
    leg_loads: dict[tuple[str, int], float] = defaultdict(float)
    yard_loads: dict[str, float] = defaultdict(float)
    total_demand = total_allocated = total_unserved = 0.0

    for allocation in report.od_allocations:
        pair = (allocation.origin, allocation.destination)
        if pair in seen_pairs:
            raise CargoCalculationError(f"Duplicate OD allocation result for {pair}.")
        seen_pairs.add(pair)
        original = float(allocation.original_demand_teu_per_week)
        allocated = float(allocation.allocated_demand_teu_per_week)
        unserved = float(allocation.unserved_demand_teu_per_week)
        if min(original, allocated, unserved) < -_TOLERANCE or allocated > original + _TOLERANCE:
            raise CargoCalculationError(f"Invalid allocation quantities for {pair}.")
        if not math.isclose(original, allocated + unserved, rel_tol=0.0, abs_tol=_TOLERANCE):
            raise CargoCalculationError(f"Demand conservation failed for {pair}.")
        flow_sum = sum(float(flow.allocated_teu_per_week) for flow in allocation.path_flows)
        if not math.isclose(allocated, flow_sum, rel_tol=0.0, abs_tol=_TOLERANCE):
            raise CargoCalculationError(f"Path flows do not reconcile for {pair}.")
        if original == 0 and allocation.path_flows:
            raise CargoCalculationError(f"Zero-demand pair {pair} has allocated path flows.")
        total_demand += original
        total_allocated += allocated
        total_unserved += unserved

        for flow in allocation.path_flows:
            path = flow.path
            amount = float(flow.allocated_teu_per_week)
            if amount <= 0:
                raise CargoCalculationError(f"Non-positive path flow found for {pair}.")
            if (
                not path.service_legs
                or path.port_sequence[0] != allocation.origin
                or path.port_sequence[-1] != allocation.destination
                or len(path.port_sequence) != len(path.service_legs) + 1
            ):
                raise CargoCalculationError(f"Invalid path endpoints or length for {pair}.")
            actual_transfers: list[str] = []
            previous_service: str | None = None
            distance = 0.0
            for index, leg in enumerate(path.service_legs):
                key = (leg.service_id, leg.sequence_number)
                if service_legs.get(key) != leg:
                    raise CargoCalculationError(
                        f"Path for {pair} uses a leg not present in the active service network."
                    )
                if (
                    leg.origin != path.port_sequence[index]
                    or leg.destination != path.port_sequence[index + 1]
                ):
                    raise CargoCalculationError(f"Discontinuous route path for {pair}.")
                if previous_service is not None and leg.service_id != previous_service:
                    transfer_port = leg.origin
                    if transfer_port not in ports:
                        raise CargoCalculationError(
                            f"Transfer at {transfer_port} is not permitted or has no yard capacity."
                        )
                    actual_transfers.append(transfer_port)
                    yard_loads[transfer_port] += amount
                previous_service = leg.service_id
                leg_loads[key] += amount
                distance += float(leg.distance_nm)
            if tuple(actual_transfers) != path.transshipment_ports:
                raise CargoCalculationError(
                    f"Transshipment events do not match route changes for {pair}."
                )
            if not math.isclose(distance, path.distance_nm, rel_tol=0.0, abs_tol=_TOLERANCE):
                raise CargoCalculationError(f"Path distance does not reconcile for {pair}.")

    if not math.isclose(
        total_demand,
        float(report.total_allocated_teu_per_week)
        + float(report.total_unserved_teu_per_week),
        rel_tol=0.0,
        abs_tol=_TOLERANCE,
    ):
        raise CargoCalculationError("Network-level demand conservation failed.")
    if not math.isclose(
        total_demand, report.total_demand_teu_per_week, rel_tol=0.0, abs_tol=_TOLERANCE
    ) or not math.isclose(
        total_allocated,
        report.total_allocated_teu_per_week,
        rel_tol=0.0,
        abs_tol=_TOLERANCE,
    ) or not math.isclose(
        total_unserved,
        report.total_unserved_teu_per_week,
        rel_tol=0.0,
        abs_tol=_TOLERANCE,
    ):
        raise CargoCalculationError("Cargo report totals do not reconcile to OD allocations.")

    for service in report.services:
        for leg in service.legs:
            load = leg_loads[(leg.service_id, leg.sequence_number)]
            limit = (
                float(leg.nominal_capacity_teu)
                * leg.frequency_round_trips_per_week
                * report.max_slot_utilization_fraction
            )
            if load > limit + _TOLERANCE:
                raise CargoCalculationError(
                    f"Cargo allocation exceeds {leg.service_id} leg {leg.sequence_number} "
                    f"capacity ({load} > {limit} TEU/week)."
                )
    for port in report.transfer_ports:
        load = yard_loads[port.port_code]
        capacity = port.transshipment_capacity_teu_per_week
        if capacity is None or load > capacity + _TOLERANCE:
            raise CargoCalculationError(
                f"Cargo allocation exceeds transfer yard capacity at {port.port_code}."
            )