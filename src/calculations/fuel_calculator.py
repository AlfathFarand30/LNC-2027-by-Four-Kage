"""Fuel consumption calculations using source vessel rates and route schedules."""

from __future__ import annotations

import math
from collections.abc import Sequence

from src.calculations.models import (
    CalculationInputSnapshot,
    FuelConsumptionReport,
    RouteFuelResult,
    ScheduleResult,
)
from src.calculations.units import (
    FuelTons,
    HOURS_PER_DAY,
    Knots,
    WEEKS_PER_YEAR,
)


class FuelCalculationError(ValueError):
    """Raised when fuel inputs are invalid or a vessel speed is unsupported."""


def _finite_nonnegative(value: float, description: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise FuelCalculationError(f"{description} must be a finite number.") from error
    if not math.isfinite(number) or number < 0:
        raise FuelCalculationError(f"{description} must be finite and nonnegative.")
    return number


def calculate_fuel_consumption(
    snapshot: CalculationInputSnapshot,
    schedules: Sequence[ScheduleResult],
) -> FuelConsumptionReport:
    """Calculate route and network fuel totals from scheduled round trips.

    Fuel rates come from the processed vessel specification for the exact
    vessel-class/speed pair. Schedule handling hours are used once; fleet size
    is intentionally not a multiplier because route frequency is already the
    number of round trips per week.
    """
    weeks_value = snapshot.financial_parameters.operating_weeks_per_year.normalized_value
    if (
        isinstance(weeks_value, bool)
        or not isinstance(weeks_value, (int, float))
        or not math.isfinite(float(weeks_value))
        or int(weeks_value) != weeks_value
        or int(weeks_value) != WEEKS_PER_YEAR
    ):
        raise FuelCalculationError(
            f"Operating weeks per year must match the validated source value "
            f"of {WEEKS_PER_YEAR}."
        )
    operating_weeks = int(weeks_value)
    if snapshot.operational_configuration.operating_weeks_per_year != operating_weeks:
        raise FuelCalculationError(
            "Operational configuration and normalized operating weeks disagree."
        )

    specifications = {}
    for specification in snapshot.vessel_specifications:
        key = (specification.vessel_type, float(specification.speed_kn))
        if key in specifications:
            raise FuelCalculationError(
                f"Duplicate vessel specification for {key[0]} at {key[1]} knots."
            )
        specifications[key] = specification

    seen_routes: set[str] = set()
    route_results: list[RouteFuelResult] = []
    for schedule in schedules:
        if schedule.route_code in seen_routes:
            raise FuelCalculationError(
                f"Duplicate schedule for route {schedule.route_code!r}."
            )
        seen_routes.add(schedule.route_code)
        frequency = schedule.frequency_round_trips_per_week
        if (
            isinstance(frequency, bool)
            or not isinstance(frequency, int)
            or frequency < 0
        ):
            raise FuelCalculationError(
                f"{schedule.route_code}: frequency must be a nonnegative integer."
            )

        speed = _finite_nonnegative(schedule.speed_kn, "Vessel speed")
        if speed == 0:
            raise FuelCalculationError("Vessel speed must be positive.")
        specification = specifications.get((schedule.vessel_type, speed))
        if specification is None:
            raise FuelCalculationError(
                f"{schedule.route_code}: no processed fuel rate for vessel "
                f"{schedule.vessel_type} at {speed} knots."
            )

        sea_rate = _finite_nonnegative(
            specification.sea_fuel_ton_per_day,
            f"{schedule.vessel_type} sea fuel rate",
        )
        berth_rate = _finite_nonnegative(
            specification.berth_fuel_ton_per_day,
            f"{schedule.vessel_type} berth fuel rate",
        )
        sailing_hours = _finite_nonnegative(
            schedule.round_trip_sailing_hours,
            f"{schedule.route_code} round-trip sailing hours",
        )
        handling_hours = _finite_nonnegative(
            schedule.round_trip_handling_hours,
            f"{schedule.route_code} round-trip handling hours",
        )

        sea_fuel = sailing_hours / HOURS_PER_DAY * sea_rate
        berth_fuel = handling_hours / HOURS_PER_DAY * berth_rate
        fuel_per_round_trip = sea_fuel + berth_fuel
        weekly_fuel = fuel_per_round_trip * frequency
        annual_fuel = weekly_fuel * operating_weeks
        route_results.append(
            RouteFuelResult(
                route_code=schedule.route_code,
                vessel_type=schedule.vessel_type,
                speed_kn=Knots(speed),
                frequency_round_trips_per_week=frequency,
                sea_fuel_tons_per_round_trip=FuelTons(sea_fuel),
                berth_fuel_tons_per_round_trip=FuelTons(berth_fuel),
                fuel_tons_per_round_trip=FuelTons(fuel_per_round_trip),
                weekly_fuel_tons=FuelTons(weekly_fuel),
                annual_fuel_tons=FuelTons(annual_fuel),
            )
        )

    total_weekly = sum(float(result.weekly_fuel_tons) for result in route_results)
    total_annual = sum(float(result.annual_fuel_tons) for result in route_results)
    return FuelConsumptionReport(
        route_results=tuple(route_results),
        operating_weeks_per_year=operating_weeks,
        total_weekly_fuel_tons=FuelTons(total_weekly),
        total_annual_fuel_tons=FuelTons(total_annual),
    )