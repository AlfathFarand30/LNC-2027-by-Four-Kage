
"""Environmental metrics derived from annual fuel and transport work."""

from __future__ import annotations

import math

from src.calculations.models import (
    CalculationInputSnapshot,
    CargoAllocationReport,
    CO2IntensityKgPerTEUKilometer,
    EnvironmentalMetricStatus,
    EnvironmentalPerformance,
    FuelConsumptionReport,
    TEUKilometers,
)
from src.calculations.units import (
    CO2_TONS_PER_FUEL_TON,
    CO2Kilograms,
    CO2Tons,
    FuelTons,
    KM_PER_NM,
    co2_tons_to_kg,
    fuel_to_co2_tons,
)


class EmissionsCalculationError(ValueError):
    """Raised when emissions or transport-work inputs are inconsistent."""


def calculate_environmental_performance(
    snapshot: CalculationInputSnapshot,
    fuel: FuelConsumptionReport,
    cargo: CargoAllocationReport,
) -> EnvironmentalPerformance:
    """Calculate annual emissions and OD-based/network-based CO2 intensity."""

    weeks = snapshot.financial_parameters.operating_weeks_per_year.normalized_value

    if (
        isinstance(weeks, bool)
        or not isinstance(weeks, (int, float))
        or not math.isfinite(float(weeks))
        or int(weeks) != weeks
        or int(weeks) != fuel.operating_weeks_per_year
        or snapshot.operational_configuration.operating_weeks_per_year
        != int(weeks)
    ):
        raise EmissionsCalculationError(
            "Fuel report and normalized operating weeks are inconsistent."
        )

    emission_factor = (
        snapshot.financial_parameters.co2_emission_factor.normalized_value
    )
    if (
        not isinstance(emission_factor, (int, float))
        or not math.isfinite(float(emission_factor))
        or not math.isclose(
            float(emission_factor),
            CO2_TONS_PER_FUEL_TON,
            rel_tol=0.0,
            abs_tol=1e-12,
        )
    ):
        raise EmissionsCalculationError(
            "Normalized CO2 factor does not match the validated unit conversion."
        )

    distance_factor = (
        snapshot.financial_parameters.distance_conversion_km_per_nm.normalized_value
    )
    if (
        not isinstance(distance_factor, (int, float))
        or not math.isfinite(float(distance_factor))
        or not math.isclose(
            float(distance_factor),
            KM_PER_NM,
            rel_tol=0.0,
            abs_tol=1e-12,
        )
    ):
        raise EmissionsCalculationError(
            "Normalized distance factor does not match the validated unit conversion."
        )

    annual_fuel = float(fuel.total_annual_fuel_tons)
    if not math.isfinite(annual_fuel) or annual_fuel < 0:
        raise EmissionsCalculationError(
            "Annual fuel must be finite and nonnegative."
        )

    annual_co2_tons = fuel_to_co2_tons(FuelTons(annual_fuel))
    annual_co2_kg = co2_tons_to_kg(annual_co2_tons)

    # ---------------------------------------------------------
    # 1. OD-BASED TRANSPORT WORK
    # Uses direct distance between origin and destination.
    # ---------------------------------------------------------

    od_transport_work = 0.0

    for allocation in cargo.od_allocations:
        allocated_teu = float(allocation.allocated_demand_teu_per_week)

        if not math.isfinite(allocated_teu) or allocated_teu < 0:
            raise EmissionsCalculationError(
                f"{allocation.origin}/{allocation.destination}: allocated TEU "
                "must be finite and nonnegative."
            )

        try:
            direct_distance_km = float(
                snapshot.distance_matrix.distance_km(
                    allocation.origin,
                    allocation.destination,
                )
            )
        except KeyError as error:
            raise EmissionsCalculationError(
                f"Unknown OD pair {allocation.origin}/{allocation.destination}."
            ) from error

        if not math.isfinite(direct_distance_km) or direct_distance_km < 0:
            raise EmissionsCalculationError(
                f"{allocation.origin}/{allocation.destination}: direct distance "
                "must be finite and nonnegative."
            )

        od_transport_work += (
            allocated_teu * int(weeks) * direct_distance_km
        )

    if not math.isfinite(od_transport_work):
        raise EmissionsCalculationError(
            "Annual OD-based transport work is not finite."
        )

    if od_transport_work == 0:
        od_intensity = None
        od_status = (
            EnvironmentalMetricStatus.NOT_APPLICABLE_ZERO_TRANSPORT_WORK
        )
    else:
        od_intensity = CO2IntensityKgPerTEUKilometer(
            float(annual_co2_kg) / od_transport_work
        )
        od_status = EnvironmentalMetricStatus.DEFINED

    # ---------------------------------------------------------
    # 2. NETWORK-BASED TRANSPORT WORK
    # Uses the actual distance of every allocated cargo path.
    # Each path flow is counted once.
    # ---------------------------------------------------------

    network_transport_work_nm_per_week = 0.0

    for allocation in cargo.od_allocations:
        for flow in allocation.path_flows:
            allocated_teu = float(flow.allocated_teu_per_week)
            path_distance_nm = float(flow.path.distance_nm)

            if not math.isfinite(allocated_teu) or allocated_teu < 0:
                raise EmissionsCalculationError(
                    f"{allocation.origin}/{allocation.destination}: path "
                    "allocated TEU must be finite and nonnegative."
                )

            if not math.isfinite(path_distance_nm) or path_distance_nm < 0:
                raise EmissionsCalculationError(
                    f"{allocation.origin}/{allocation.destination}: path "
                    "distance must be finite and nonnegative."
                )

            network_transport_work_nm_per_week += (
                allocated_teu * path_distance_nm
            )

    network_transport_work = (
        network_transport_work_nm_per_week
        * int(weeks)
        * float(distance_factor)
    )

    if not math.isfinite(network_transport_work):
        raise EmissionsCalculationError(
            "Annual network-based transport work is not finite."
        )

    if network_transport_work == 0:
        network_intensity = None
        network_status = (
            EnvironmentalMetricStatus.NOT_APPLICABLE_ZERO_TRANSPORT_WORK
        )
    else:
        network_intensity = CO2IntensityKgPerTEUKilometer(
            float(annual_co2_kg) / network_transport_work
        )
        network_status = EnvironmentalMetricStatus.DEFINED

    return EnvironmentalPerformance(
        annual_fuel_tons=FuelTons(annual_fuel),
        annual_co2_tons=CO2Tons(float(annual_co2_tons)),
        annual_co2_kg=CO2Kilograms(float(annual_co2_kg)),

        annual_transport_work_teu_km=TEUKilometers(
            od_transport_work
        ),
        co2_intensity_kg_per_teu_km=od_intensity,
        co2_intensity_status=od_status,

        annual_network_transport_work_teu_km=TEUKilometers(
            network_transport_work
        ),
        network_co2_intensity_kg_per_teu_km=network_intensity,
        network_co2_intensity_status=network_status,
    )
