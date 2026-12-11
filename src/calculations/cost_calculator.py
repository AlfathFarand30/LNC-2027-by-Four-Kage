"""Financial cost and revenue calculations for the maritime network."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional


WEEKS_PER_YEAR = 52
DAYS_PER_YEAR = 365
DEFAULT_LAYUP_FACTOR = 0.35
_TOLERANCE = 1e-8


class FinancialCalculationError(ValueError):
    """Raised when financial inputs are incomplete or inconsistent."""


@dataclass(frozen=True)
class FinancialCostBreakdown:
    """Annual financial performance. Monetary values are in Rp million/year."""

    annual_revenue_million_idr: float
    annual_fleet_cost_million_idr: float
    annual_fuel_cost_million_idr: float
    annual_port_call_cost_million_idr: float
    annual_handling_cost_million_idr: float
    annual_transshipment_surcharge_million_idr: float
    annual_total_handling_transshipment_million_idr: float
    annual_total_operating_cost_million_idr: float
    annual_contribution_million_idr: float

    annual_transported_teu: float
    cost_per_teu_million_idr: Optional[float]

    port_call_cost_basis: str
    warnings: tuple[str, ...] = ()


def _read(obj: Any, *names: str, default: Any = None) -> Any:
    """Read the first available attribute or dictionary key."""
    for name in names:
        if isinstance(obj, dict) and name in obj:
            return obj[name]
        if hasattr(obj, name):
            return getattr(obj, name)
    return default


def _required(obj: Any, description: str, *names: str) -> Any:
    value = _read(obj, *names)
    if value is None:
        raise FinancialCalculationError(
            f"Missing {description}. Expected one of: {', '.join(names)}"
        )
    return value


def _number(value: Any, description: str) -> float:
    if isinstance(value, bool):
        raise FinancialCalculationError(
            f"{description} must be numeric; received {value!r}"
        )
    try:
        result = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise FinancialCalculationError(
            f"{description} must be numeric; received {value!r}"
        ) from exc

    if not math.isfinite(result):
        raise FinancialCalculationError(
            f"{description} must be finite; received {value!r}"
        )
    if result < 0:
        raise FinancialCalculationError(
            f"{description} cannot be negative; received {result}"
        )
    return result


def _period_count(value: int, description: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise FinancialCalculationError(
            f"{description} must be a positive integer; received {value!r}"
        )
    return value


def _unique_index(
    records: Iterable[Any],
    key: Callable[[Any], Any],
    description: str,
) -> dict[Any, Any]:
    result: dict[Any, Any] = {}
    for record in records:
        record_key = key(record)
        if record_key in result:
            raise FinancialCalculationError(
                f"Duplicate {description} record for {record_key!r}"
            )
        result[record_key] = record
    return result


def _port_code(value: Any) -> str:
    return str(value).strip().upper()


def _build_tariff_lookup(tariff_records: Iterable[Any]) -> dict[tuple[str, str], Any]:
    lookup: dict[tuple[str, str], Any] = {}

    for record in tariff_records:
        origin = _port_code(
            _required(record, "tariff origin", "origin_port", "origin", "origin_code")
        )
        destination = _port_code(
            _required(
                record,
                "tariff destination",
                "destination_port",
                "destination",
                "destination_code",
            )
        )
        key = (origin, destination)

        if key in lookup:
            raise FinancialCalculationError(
                f"Duplicate tariff record for {origin} -> {destination}"
            )

        lookup[key] = record

    return lookup


def _get_defined_tariff(record: Any, origin: str, destination: str) -> float:
    status = _read(record, "status", "tariff_status")
    status_text = getattr(status, "value", status)
    status_text = str(status_text).upper() if status_text is not None else ""

    if status_text in {"UNDEFINED", "NOT_DEFINED", "NONE"}:
        raise FinancialCalculationError(
            f"Cargo was allocated on {origin} -> {destination}, "
            "but its tariff is UNDEFINED."
        )

    tariff = _required(
        record,
        f"tariff for {origin} -> {destination}",
        "amount_million_idr_per_teu",
        "tariff_million_idr_per_teu",
        "freight_tariff_million_idr_per_teu",
        "rate_million_idr_per_teu",
        "tariff",
        "freight_rate",
    )
    return _number(tariff, f"Tariff {origin} -> {destination}")


def calculate_annual_revenue(
    cargo_allocation: Any,
    tariff_records: Iterable[Any],
    weeks_per_year: int = WEEKS_PER_YEAR,
) -> float:
    """Calculate annual revenue from actually allocated cargo, not total demand."""
    weeks_per_year = _period_count(weeks_per_year, "Weeks per year")
    tariff_lookup = _build_tariff_lookup(tariff_records)
    weekly_revenue = 0.0

    for od in _required(
        cargo_allocation, "OD allocations", "od_allocations"
    ):
        origin = _port_code(
            _required(od, "OD origin", "origin_port", "origin", "origin_code")
        )
        destination = _port_code(
            _required(
                od,
                "OD destination",
                "destination_port",
                "destination",
                "destination_code",
            )
        )

        allocated_teu = 0.0
        for flow in _required(od, "OD path flows", "path_flows"):
            allocated_teu += _number(
                _required(
                    flow,
                    "allocated TEU per week",
                    "allocated_teu_per_week",
                ),
                f"Allocated TEU for {origin} -> {destination}",
            )

        if allocated_teu <= _TOLERANCE:
            continue

        tariff_record = tariff_lookup.get((origin, destination))
        if tariff_record is None:
            raise FinancialCalculationError(
                f"Missing tariff record for allocated OD {origin} -> {destination}"
            )

        tariff = _get_defined_tariff(tariff_record, origin, destination)
        weekly_revenue += allocated_teu * tariff

    return weekly_revenue * weeks_per_year


def calculate_annual_fleet_cost(
    fleet_plan: Any,
    fleet_costs: Iterable[Any],
    layup_factor: float = DEFAULT_LAYUP_FACTOR,
    days_per_year: int = DAYS_PER_YEAR,
) -> float:
    """Calculate annual owned, chartered, and laid-up fleet costs."""
    days_per_year = _period_count(days_per_year, "Days per year")
    layup_factor = _number(layup_factor, "Lay-up factor")
    if layup_factor > 1:
        raise FinancialCalculationError("Lay-up factor must be between 0 and 1.")

    cost_lookup = _unique_index(
        fleet_costs,
        lambda item: str(
            _required(item, "fleet vessel type", "vessel_type")
        ).upper(),
        "fleet cost",
    )

    annual_cost = 0.0

    allocations = _required(fleet_plan, "fleet allocations", "allocations")
    seen_types: set[str] = set()
    for allocation in allocations:
        vessel_type = str(
            _required(allocation, "allocation vessel type", "vessel_type")
        ).upper()
        if vessel_type in seen_types:
            raise FinancialCalculationError(
                f"Duplicate fleet allocation for vessel type {vessel_type}"
            )
        seen_types.add(vessel_type)

        cost_record = cost_lookup.get(vessel_type)
        if cost_record is None:
            raise FinancialCalculationError(
                f"Missing fleet cost record for vessel type {vessel_type}"
            )

        owned_active = _number(
            _required(allocation, "active owned vessels", "owned_active"),
            f"{vessel_type} owned active vessels",
        )
        chartered = _number(
            _required(allocation, "chartered vessels", "chartered"),
            f"{vessel_type} chartered vessels",
        )
        owned_laid_up = _number(
            _required(allocation, "laid-up owned vessels", "owned_laid_up"),
            f"{vessel_type} laid-up vessels",
        )
        for count_name, count in (
            ("active owned vessels", owned_active),
            ("chartered vessels", chartered),
            ("laid-up owned vessels", owned_laid_up),
        ):
            if not count.is_integer():
                raise FinancialCalculationError(
                    f"{vessel_type} {count_name} must be an integer."
                )
        owned_available = _number(
            _required(allocation, "available owned vessels", "owned_available"),
            f"{vessel_type} available owned vessels",
        )
        charter_available = _number(
            _required(
                allocation,
                "available chartered vessels",
                "charter_available",
            ),
            f"{vessel_type} available chartered vessels",
        )
        vessels_required = _number(
            _required(allocation, "required vessels", "vessels_required"),
            f"{vessel_type} required vessels",
        )
        if any(
            not count.is_integer()
            for count in (owned_available, charter_available, vessels_required)
        ):
            raise FinancialCalculationError(
                f"{vessel_type} fleet totals must be integers."
            )
        if (
            owned_active + owned_laid_up != owned_available
            or chartered > charter_available
            or owned_active + chartered != vessels_required
        ):
            raise FinancialCalculationError(
                f"{vessel_type} fleet allocation counts are inconsistent."
            )

        owned_daily = _number(
            _required(
                cost_record,
                "owned fixed daily cost",
                "owned_fixed_cost_million_idr_per_day",
            ),
            f"{vessel_type} owned daily cost",
        )
        charter_daily = _number(
            _required(
                cost_record,
                "charter daily cost",
                "charter_cost_million_idr_per_day",
            ),
            f"{vessel_type} charter daily cost",
        )

        daily_cost = (
            owned_active * owned_daily
            + chartered * charter_daily
            + owned_laid_up * owned_daily * layup_factor
        )
        annual_cost += daily_cost * days_per_year

    return annual_cost


def calculate_annual_fuel_cost(
    fuel_report: Any,
    fuel_price_million_idr_per_ton: float,
) -> float:
    """Calculate annual fuel cost using the existing fuel report."""
    annual_fuel_tons = _number(
        _required(
            fuel_report,
            "annual fuel consumption",
            "total_annual_fuel_tons",
        ),
        "Annual fuel consumption",
    )
    fuel_price = _number(
        fuel_price_million_idr_per_ton,
        "Fuel price (Rp million/ton)",
    )
    return annual_fuel_tons * fuel_price


def calculate_annual_handling_cost(
    cargo_allocation: Any,
    weeks_per_year: int = WEEKS_PER_YEAR,
) -> tuple[float, float]:
    """
    Calculate annual cargo handling and transshipment surcharge costs.

    Path-level costs are already calculated by cargo_calculator.
    Do not recalculate handling moves or surcharge basis here.
    """
    weeks_per_year = _period_count(weeks_per_year, "Weeks per year")
    weekly_handling = 0.0
    weekly_surcharge = 0.0

    for od in _required(
        cargo_allocation, "OD allocations", "od_allocations"
    ):
        for flow in _required(od, "OD path flows", "path_flows"):
            allocated_teu = _number(
                _required(
                    flow,
                    "allocated TEU per week",
                    "allocated_teu_per_week",
                ),
                "Allocated TEU per week",
            )
            if allocated_teu <= _TOLERANCE:
                continue

            path = _required(flow, "cargo path", "path")

            handling_per_teu = _number(
                _required(
                    path,
                    "path handling cost per TEU",
                    "handling_cost_million_idr_per_teu",
                ),
                "Path handling cost per TEU",
            )
            surcharge_per_teu = _number(
                _required(
                    path,
                    "path transshipment surcharge per TEU",
                    "transshipment_surcharge_million_idr_per_teu",
                ),
                "Transshipment surcharge per TEU",
            )

            weekly_handling += allocated_teu * handling_per_teu
            weekly_surcharge += allocated_teu * surcharge_per_teu

    return (
        weekly_handling * weeks_per_year,
        weekly_surcharge * weeks_per_year,
    )


def calculate_annual_port_call_cost(
    route_analyses: Iterable[Any],
    schedules: Iterable[Any],
    fleet_costs: Iterable[Any],
    ports: Iterable[Any],
    weeks_per_year: int = WEEKS_PER_YEAR,
) -> float:
    """
    Calculate port-call cost using the source-confirmed per-visit formula.

    Formula:
        frequency × visits per round trip × base call cost × port factor × 52
    """
    weeks_per_year = _period_count(weeks_per_year, "Weeks per year")
    schedule_lookup = _unique_index(
        schedules,
        lambda item: str(
            _required(item, "schedule route code", "route_code")
        ).upper(),
        "schedule",
    )
    fleet_cost_lookup = _unique_index(
        fleet_costs,
        lambda item: str(
            _required(item, "fleet vessel type", "vessel_type")
        ).upper(),
        "fleet cost",
    )
    port_lookup = _unique_index(
        ports,
        lambda item: _port_code(_required(item, "port code", "port_code")),
        "port master",
    )

    annual_cost = 0.0
    seen_routes: set[str] = set()

    for route in route_analyses:
        route_code = str(
            _required(route, "route code", "route_code")
        ).upper()
        if route_code in seen_routes:
            raise FinancialCalculationError(
                f"Duplicate route analysis for route {route_code}"
            )
        seen_routes.add(route_code)
        schedule = schedule_lookup.get(route_code)

        if schedule is None:
            raise FinancialCalculationError(
                f"Missing schedule for route {route_code}"
            )

        vessel_type = str(
            _required(schedule, "schedule vessel type", "vessel_type")
        ).upper()
        fleet_record = fleet_cost_lookup.get(vessel_type)

        if fleet_record is None:
            raise FinancialCalculationError(
                f"Missing fleet cost record for vessel type {vessel_type}"
            )

        frequency = _number(
            _required(
                schedule,
                "round trips per week",
                "frequency_round_trips_per_week",
            ),
            f"{route_code} frequency",
        )
        base_call_cost = _number(
            _required(
                fleet_record,
                "base port-call cost",
                "base_port_call_cost_million_idr",
            ),
            f"{vessel_type} base port-call cost",
        )

        for visit in _required(route, "port visits", "port_visits"):
            port_code = _port_code(
                _required(visit, "visited port code", "port_code")
            )
            port = port_lookup.get(port_code)

            if port is None:
                raise FinancialCalculationError(
                    f"Missing port master record for {port_code}"
                )

            visits_per_round_trip = _number(
                _required(
                    visit,
                    "visits per round trip",
                    "visits_per_round_trip",
                ),
                f"{route_code} visits at {port_code}",
            )
            factor = _number(
                _required(
                    port,
                    "port-call cost factor",
                    "port_call_cost_factor",
                ),
                f"{port_code} port-call factor",
            )

            annual_cost += (
                frequency
                * visits_per_round_trip
                * base_call_cost
                * factor
                * weeks_per_year
            )

    return annual_cost


def calculate_financial_costs(
    *,
    cargo_allocation: Any,
    fleet_plan: Any,
    fuel_report: Any,
    tariff_records: Iterable[Any],
    fleet_costs: Iterable[Any],
    route_analyses: Iterable[Any],
    schedules: Iterable[Any],
    ports: Iterable[Any],
    fuel_price_million_idr_per_ton: float,
    layup_factor: float = DEFAULT_LAYUP_FACTOR,
    weeks_per_year: int = WEEKS_PER_YEAR,
    days_per_year: int = DAYS_PER_YEAR,
) -> FinancialCostBreakdown:
    """Calculate the complete annual financial breakdown."""
    weeks_per_year = _period_count(weeks_per_year, "Weeks per year")
    days_per_year = _period_count(days_per_year, "Days per year")
    # Materialize iterables so each component can safely traverse them.
    tariff_records = tuple(tariff_records)
    fleet_costs = tuple(fleet_costs)
    route_analyses = tuple(route_analyses)
    schedules = tuple(schedules)
    ports = tuple(ports)

    revenue = calculate_annual_revenue(
        cargo_allocation, tariff_records, weeks_per_year
    )
    fleet_cost = calculate_annual_fleet_cost(
        fleet_plan, fleet_costs, layup_factor, days_per_year
    )
    fuel_cost = calculate_annual_fuel_cost(
        fuel_report, fuel_price_million_idr_per_ton
    )
    handling_cost, surcharge_cost = calculate_annual_handling_cost(
        cargo_allocation, weeks_per_year
    )
    port_call_cost = calculate_annual_port_call_cost(
        route_analyses,
        schedules,
        fleet_costs,
        ports,
        weeks_per_year,
    )

    handling_total = handling_cost + surcharge_cost
    total_cost = fleet_cost + fuel_cost + port_call_cost + handling_total
    contribution = revenue - total_cost

    reported_weekly_transported_teu = _number(
        _required(
            cargo_allocation,
            "total allocated TEU per week",
            "total_allocated_teu_per_week",
            "total_allocated_demand_teu_per_week",
        ),
        "Total allocated TEU per week",
    )
    weekly_transported_teu = sum(
        _number(
            _required(
                flow,
                "allocated TEU per week",
                "allocated_teu_per_week",
            ),
            "Allocated TEU per week",
        )
        for od in _required(
            cargo_allocation, "OD allocations", "od_allocations"
        )
        for flow in _required(od, "OD path flows", "path_flows")
    )
    if not math.isclose(
        weekly_transported_teu,
        reported_weekly_transported_teu,
        rel_tol=0.0,
        abs_tol=_TOLERANCE,
    ):
        raise FinancialCalculationError(
            "Cargo allocation total disagrees with the sum of its allocated path flows."
        )
    annual_transported_teu = weekly_transported_teu * weeks_per_year

    cost_per_teu = (
        total_cost / annual_transported_teu
        if annual_transported_teu > _TOLERANCE
        else None
    )

    return FinancialCostBreakdown(
        annual_revenue_million_idr=revenue,
        annual_fleet_cost_million_idr=fleet_cost,
        annual_fuel_cost_million_idr=fuel_cost,
        annual_port_call_cost_million_idr=port_call_cost,
        annual_handling_cost_million_idr=handling_cost,
        annual_transshipment_surcharge_million_idr=surcharge_cost,
        annual_total_handling_transshipment_million_idr=handling_total,
        annual_total_operating_cost_million_idr=total_cost,
        annual_contribution_million_idr=contribution,
        annual_transported_teu=annual_transported_teu,
        cost_per_teu_million_idr=cost_per_teu,
        port_call_cost_basis="SOURCE_CONFIRMED_PER_VISIT",
        warnings=(),
    )