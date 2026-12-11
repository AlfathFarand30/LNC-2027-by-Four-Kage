
"""Generate configuration-independent cargo path templates for optimization."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from src.calculations.models import (
    CalculationInputSnapshot,
    CargoAllocationPolicy,
    TariffStatus,
)
from src.calculations.cargo_calculator import (
    _enumerate_paths,
    build_route_services,
)
from src.optimization.alternatives import ServiceAlternative


ServiceLegKey = tuple[str, int]
ODPair = tuple[str, str]


@dataclass(frozen=True)
class CargoPathTemplate:
    """A cargo path candidate independent of a specific service frequency."""

    path_id: str
    origin: str
    destination: str
    route_codes: tuple[str, ...]
    service_leg_keys: tuple[ServiceLegKey, ...]
    port_sequence: tuple[str, ...]
    transshipment_ports: tuple[str, ...]
    distance_nm: float
    handling_moves: int
    handling_cost_million_idr_per_teu: float
    transshipment_surcharge_million_idr_per_teu: float
    margin_million_idr_per_teu: float

    @property
    def required_route_codes(self) -> frozenset[str]:
        return frozenset(self.route_codes)


@dataclass(frozen=True)
class ODPathSet:
    """All generated path candidates for one origin-destination pair."""

    origin: str
    destination: str
    demand_teu_per_week: float
    tariff_million_idr_per_teu: float | None
    tariff_status: TariffStatus
    paths: tuple[CargoPathTemplate, ...]
    skipped_reason: str | None = None

    @property
    def od_pair(self) -> ODPair:
        return (self.origin, self.destination)


@dataclass(frozen=True)
class CargoPathGenerationResult:
    """Complete path-generation output for the optimization model."""

    od_path_sets: tuple[ODPathSet, ...]
    paths: tuple[CargoPathTemplate, ...]
    unreachable_od_pairs: tuple[ODPair, ...]
    skipped_od_pairs: tuple[ODPair, ...]


def _validate_inputs(
    snapshot: CalculationInputSnapshot,
    alternatives: Sequence[ServiceAlternative],
    surcharge: float,
) -> None:
    """Validate the source data and service alternatives."""

    if not math.isfinite(surcharge) or surcharge < 0:
        raise ValueError(
            "Transshipment surcharge must be finite and non-negative."
        )

    if not alternatives:
        raise ValueError("No service alternatives were provided.")

    alternative_ids = [
        alternative.alternative_id
        for alternative in alternatives
    ]

    if len(alternative_ids) != len(set(alternative_ids)):
        raise ValueError("Duplicate service alternative IDs detected.")

    demand_pairs = [
        (record.origin, record.destination)
        for record in snapshot.demand_records
    ]

    tariff_pairs = [
        (record.origin, record.destination)
        for record in snapshot.tariff_records
    ]

    if len(demand_pairs) != len(set(demand_pairs)):
        raise ValueError("Duplicate demand OD records detected.")

    if len(tariff_pairs) != len(set(tariff_pairs)):
        raise ValueError("Duplicate tariff OD records detected.")

    if set(demand_pairs) != set(tariff_pairs):
        raise ValueError(
            "Demand and tariff OD pairs do not match."
        )

    port_codes = [
        port.port_code
        for port in snapshot.ports
    ]

    if len(port_codes) != len(set(port_codes)):
        raise ValueError("Duplicate port codes detected.")


def _representative_alternatives(
    alternatives: Sequence[ServiceAlternative],
) -> tuple[ServiceAlternative, ...]:
    """
    Select one representative alternative per route.

    Path topology is identical across frequency alternatives of
    the same route. Frequency-specific capacity is handled later
    by the optimization model.
    """

    selected: dict[str, ServiceAlternative] = {}

    for alternative in sorted(
        alternatives,
        key=lambda item: item.alternative_id,
    ):
        route_code = alternative.route.route_code

        if route_code not in selected:
            selected[route_code] = alternative

    return tuple(
        selected[route_code]
        for route_code in sorted(selected)
    )


def _convert_path(
    path,
    path_id: str,
) -> CargoPathTemplate:
    """Convert a calculation-engine CargoPath into an optimization template."""

    service_leg_keys = tuple(
        (
            leg.service_id,
            leg.sequence_number,
        )
        for leg in path.service_legs
    )

    return CargoPathTemplate(
        path_id=path_id,
        origin=path.port_sequence[0],
        destination=path.port_sequence[-1],
        route_codes=tuple(path.route_codes),
        service_leg_keys=service_leg_keys,
        port_sequence=tuple(path.port_sequence),
        transshipment_ports=tuple(path.transshipment_ports),
        distance_nm=float(path.distance_nm),
        handling_moves=int(path.handling_moves),
        handling_cost_million_idr_per_teu=float(
            path.handling_cost_million_idr_per_teu
        ),
        transshipment_surcharge_million_idr_per_teu=float(
            path.transshipment_surcharge_million_idr_per_teu
        ),
        margin_million_idr_per_teu=float(
            path.margin_million_idr_per_teu
        ),
    )


def validate_path_templates(
    result: CargoPathGenerationResult,
    available_leg_keys: set[ServiceLegKey],
) -> None:
    """Validate generated path identities, continuity, and references."""

    path_ids = [
        path.path_id
        for path in result.paths
    ]

    if len(path_ids) != len(set(path_ids)):
        raise ValueError("Duplicate cargo path IDs detected.")

    for path in result.paths:
        if len(path.port_sequence) < 2:
            raise ValueError(
                f"Path {path.path_id} has fewer than two ports."
            )

        if path.port_sequence[0] != path.origin:
            raise ValueError(
                f"Path {path.path_id} has an invalid origin."
            )

        if path.port_sequence[-1] != path.destination:
            raise ValueError(
                f"Path {path.path_id} has an invalid destination."
            )

        if len(path.port_sequence) != len(path.service_leg_keys) + 1:
            raise ValueError(
                f"Path {path.path_id} has inconsistent leg and port counts."
            )

        if len(path.port_sequence) != len(set(path.port_sequence)):
            raise ValueError(
                f"Path {path.path_id} repeats a port."
            )

        if not path.service_leg_keys:
            raise ValueError(
                f"Path {path.path_id} has no service legs."
            )

        for leg_key in path.service_leg_keys:
            if leg_key not in available_leg_keys:
                raise ValueError(
                    f"Path {path.path_id} references unknown leg {leg_key}."
                )

        if not math.isfinite(path.distance_nm) or path.distance_nm < 0:
            raise ValueError(
                f"Path {path.path_id} has invalid distance."
            )

        expected_handling_moves = (
            2 + 2 * len(path.transshipment_ports)
        )

        if path.handling_moves != expected_handling_moves:
            raise ValueError(
                f"Path {path.path_id} has inconsistent handling moves."
            )

        financial_values = (
            path.handling_cost_million_idr_per_teu,
            path.transshipment_surcharge_million_idr_per_teu,
            path.margin_million_idr_per_teu,
        )

        if not all(math.isfinite(value) for value in financial_values):
            raise ValueError(
                f"Path {path.path_id} has non-finite financial values."
            )


def generate_cargo_path_templates(
    snapshot: CalculationInputSnapshot,
    alternatives: Sequence[ServiceAlternative],
    transshipment_surcharge_million_idr_per_teu: float,
    policy: CargoAllocationPolicy | None = None,
) -> CargoPathGenerationResult:
    """
    Generate feasible OD path templates for the optimization model.

    This function generates path candidates only. It does not allocate
    cargo or consume service and transshipment capacities.

    The optimization model must determine the final cargo allocation.
    """

    allocation_policy = policy or CargoAllocationPolicy()

    surcharge = float(
        transshipment_surcharge_million_idr_per_teu
    )

    _validate_inputs(
        snapshot=snapshot,
        alternatives=alternatives,
        surcharge=surcharge,
    )

    representatives = _representative_alternatives(alternatives)

    routes = [
        alternative.route
        for alternative in representatives
    ]

    schedules = [
        alternative.schedule
        for alternative in representatives
    ]

    services = build_route_services(
        snapshot=snapshot,
        routes=routes,
        schedules=schedules,
        policy=allocation_policy,
    )

    available_leg_keys: set[ServiceLegKey] = {
        (leg.service_id, leg.sequence_number)
        for service in services
        for leg in service.legs
    }

    ports = {
        port.port_code: port
        for port in snapshot.ports
    }

    transfer_ports = {
        port_code: port
        for port_code, port in ports.items()
        if (
            port.transshipment_allowed
            and port.transshipment_capacity_teu_per_week is not None
            and port.transshipment_capacity_teu_per_week > 0
        )
    }

    tariff_lookup = {
        (record.origin, record.destination): record
        for record in snapshot.tariff_records
    }

    od_path_sets: list[ODPathSet] = []
    all_paths: list[CargoPathTemplate] = []
    unreachable: list[ODPair] = []
    skipped: list[ODPair] = []

    for demand in snapshot.demand_records:
        origin = demand.origin
        destination = demand.destination
        od_pair = (origin, destination)

        demand_value = float(demand.demand_teu_per_week)
        tariff_record = tariff_lookup[od_pair]

        if not math.isfinite(demand_value) or demand_value < 0:
            raise ValueError(
                f"Invalid demand value for OD pair {od_pair}."
            )

        if tariff_record.status == TariffStatus.UNDEFINED:
            od_path_sets.append(
                ODPathSet(
                    origin=origin,
                    destination=destination,
                    demand_teu_per_week=demand_value,
                    tariff_million_idr_per_teu=None,
                    tariff_status=tariff_record.status,
                    paths=(),
                    skipped_reason="undefined_tariff",
                )
            )
            skipped.append(od_pair)
            continue

        if tariff_record.amount_million_idr_per_teu is None:
            raise ValueError(
                f"Defined tariff has no numeric amount for {od_pair}."
            )

        tariff_value = float(
            tariff_record.amount_million_idr_per_teu
        )

        if not math.isfinite(tariff_value):
            raise ValueError(
                f"Invalid tariff value for OD pair {od_pair}."
            )

        if demand_value == 0:
            od_path_sets.append(
                ODPathSet(
                    origin=origin,
                    destination=destination,
                    demand_teu_per_week=demand_value,
                    tariff_million_idr_per_teu=tariff_value,
                    tariff_status=tariff_record.status,
                    paths=(),
                    skipped_reason="zero_demand",
                )
            )
            skipped.append(od_pair)
            continue

        if origin == destination:
            od_path_sets.append(
                ODPathSet(
                    origin=origin,
                    destination=destination,
                    demand_teu_per_week=demand_value,
                    tariff_million_idr_per_teu=tariff_value,
                    tariff_status=tariff_record.status,
                    paths=(),
                    skipped_reason="same_origin_destination",
                )
            )
            skipped.append(od_pair)
            continue

        generated_paths = _enumerate_paths(
            origin=origin,
            destination=destination,
            services=services,
            transfer_ports=transfer_ports,
            tariff=tariff_value,
            ports=ports,
            surcharge_per_teu=surcharge,
            policy=allocation_policy,
        )

        generated_paths = sorted(
            generated_paths,
            key=lambda path: (
                -float(path.margin_million_idr_per_teu),
                float(path.distance_nm),
                tuple(path.port_sequence),
                tuple(
                    (
                        leg.service_id,
                        leg.sequence_number,
                    )
                    for leg in path.service_legs
                ),
            ),
        )

        templates = tuple(
            _convert_path(
                path=path,
                path_id=(
                    f"{origin}-{destination}-"
                    f"{index:04d}"
                ),
            )
            for index, path in enumerate(
                generated_paths,
                start=1,
            )
        )

        if not templates:
            unreachable.append(od_pair)

        od_path_sets.append(
            ODPathSet(
                origin=origin,
                destination=destination,
                demand_teu_per_week=demand_value,
                tariff_million_idr_per_teu=tariff_value,
                tariff_status=tariff_record.status,
                paths=templates,
            )
        )

        all_paths.extend(templates)

    result = CargoPathGenerationResult(
        od_path_sets=tuple(od_path_sets),
        paths=tuple(all_paths),
        unreachable_od_pairs=tuple(unreachable),
        skipped_od_pairs=tuple(skipped),
    )

    validate_path_templates(
        result=result,
        available_leg_keys=available_leg_keys,
    )

    return result
