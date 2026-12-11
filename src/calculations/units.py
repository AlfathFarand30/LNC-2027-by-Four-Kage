"""Unit aliases, documented conversion constants, and explicit conversions."""

from typing import NewType


NauticalMiles = NewType("NauticalMiles", float)
Kilometers = NewType("Kilometers", float)
Knots = NewType("Knots", float)
Hours = NewType("Hours", float)
Days = NewType("Days", float)
TEU = NewType("TEU", float)
FuelTons = NewType("FuelTons", float)
CO2Tons = NewType("CO2Tons", float)
CO2Kilograms = NewType("CO2Kilograms", float)
Rupiah = NewType("Rupiah", float)
RupiahMillion = NewType("RupiahMillion", float)
RupiahBillion = NewType("RupiahBillion", float)

KM_PER_NM = 1.852
HOURS_PER_DAY = 24.0
DAYS_PER_WEEK = 7
DAYS_PER_YEAR = 365
WEEKS_PER_YEAR = 52
CO2_TONS_PER_FUEL_TON = 3.114
KG_PER_TON = 1_000.0
RUPIAH_PER_MILLION = 1_000_000.0
MILLION_RUPIAH_PER_BILLION = 1_000.0
NAUTICAL_MILES_PER_KNOT_HOUR = 1.0


def nm_to_km(distance: NauticalMiles | float) -> Kilometers:
    """Convert nm to km using the factor documented in PDF Table D.8."""
    return Kilometers(float(distance) * KM_PER_NM)


def km_to_nm(distance: Kilometers | float) -> NauticalMiles:
    """Convert km to nm using the reciprocal of the documented factor."""
    return NauticalMiles(float(distance) / KM_PER_NM)


def hours_to_days(duration: Hours | float) -> Days:
    """Convert hours to days."""
    return Days(float(duration) / HOURS_PER_DAY)


def days_to_hours(duration: Days | float) -> Hours:
    """Convert days to hours."""
    return Hours(float(duration) * HOURS_PER_DAY)


def fuel_to_co2_tons(fuel: FuelTons | float) -> CO2Tons:
    """Convert fuel tons to CO2 tons using the study-case emission factor."""
    return CO2Tons(float(fuel) * CO2_TONS_PER_FUEL_TON)


def co2_tons_to_kg(emissions: CO2Tons | float) -> CO2Kilograms:
    """Convert metric tons of CO2 to kilograms."""
    return CO2Kilograms(float(emissions) * KG_PER_TON)


def million_rupiah_to_rupiah(amount: RupiahMillion | float) -> Rupiah:
    """Convert Rp million to Rp."""
    return Rupiah(float(amount) * RUPIAH_PER_MILLION)


def billion_rupiah_to_million(amount: RupiahBillion | float) -> RupiahMillion:
    """Convert Rp billion to Rp million."""
    return RupiahMillion(float(amount) * MILLION_RUPIAH_PER_BILLION)
