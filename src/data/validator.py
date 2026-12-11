"""Validation rules for normalized KPNB study-case data."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any


PORT_CODES = ("TKU", "TSM", "BNR", "PGD", "LSJ", "TRB", "KRT", "TMT", "SRD")
EN_DASH = "\u2013"
UNDEFINED_TARIFF = "UNDEFINED"
NOT_ALLOWED = "NOT_ALLOWED"


class DataValidationError(ValueError):
    """Raised when source data violates a required study-case invariant."""


def nm_to_km(distance_nm: float) -> float:
    """Convert nautical miles to kilometers using the PDF's 1.852 km/nm."""
    return float(distance_nm) * 1.852


def validate_port_codes(actual_codes: list[str] | tuple[str, ...], source: str) -> None:
    """Require the exact nine study-case ports in the documented order."""
    if tuple(actual_codes) != PORT_CODES:
        raise DataValidationError(
            f"{source} port codes must be {PORT_CODES}; received {tuple(actual_codes)}"
        )


def compute_r1_reference(
    distance_by_pair: dict[tuple[str, str], float],
    handling_hours_by_port_l: dict[str, float],
    sea_fuel_ton_per_day_l_14kn: float,
    berth_fuel_ton_per_day_l: float,
) -> dict[str, float | int]:
    """Calculate the Appendix 2 R1 example independently as a data check."""
    outbound = ("TKU", "TSM", "BNR", "KRT", "TMT", "SRD")
    one_way_distance_nm = sum(
        float(distance_by_pair[(outbound[index], outbound[index + 1])])
        for index in range(len(outbound) - 1)
    )
    round_trip_distance_nm = 2 * one_way_distance_nm
    visits_per_round_trip = {
        "TKU": 1,
        "TSM": 2,
        "BNR": 2,
        "KRT": 2,
        "TMT": 2,
        "SRD": 1,
    }
    round_trip_handling_hours = sum(
        visits_per_round_trip[port] * float(handling_hours_by_port_l[port])
        for port in outbound
    )
    one_way_handling_hours = sum(
        float(handling_hours_by_port_l[port]) for port in outbound
    )
    speed_kn = 14.0
    round_trip_days = (
        round_trip_distance_nm / speed_kn + round_trip_handling_hours
    ) / 24
    transit_days = (
        one_way_distance_nm / speed_kn + one_way_handling_hours
    ) / 24
    fuel_per_round_trip_tons = (
        round_trip_distance_nm / speed_kn / 24 * sea_fuel_ton_per_day_l_14kn
        + round_trip_handling_hours / 24 * berth_fuel_ton_per_day_l
    )
    return {
        "one_way_distance_nm": one_way_distance_nm,
        "round_trip_distance_nm": round_trip_distance_nm,
        "round_trip_handling_hours": round_trip_handling_hours,
        "round_trip_days": round_trip_days,
        "vessels_required": math.ceil(round_trip_days / 7),
        "one_way_transit_days": transit_days,
        "fuel_per_round_trip_tons": fuel_per_round_trip_tons,
    }


def assert_close(
    actual: Any, expected: float, label: str, tolerance: float = 1e-9
) -> None:
    """Raise a useful validation error when numeric values differ."""
    if not isinstance(actual, (int, float)) or not math.isclose(
        float(actual), expected, rel_tol=0.0, abs_tol=tolerance
    ):
        raise DataValidationError(f"{label}: expected {expected}, received {actual!r}")


def source_hash_mismatches(
    project_root: Path, expected_hashes: dict[str, str]
) -> list[dict[str, str | None]]:
    """Return missing or modified source files using report-stored SHA-256 hashes."""
    project_root = Path(project_root)
    mismatches = []
    for relative_path, expected_hash in expected_hashes.items():
        if relative_path.startswith("study_case/"):
            source_path = project_root / Path(relative_path)
        else:
            source_path = project_root / "data" / "raw" / relative_path
        if not source_path.is_file():
            mismatches.append(
                {
                    "source": relative_path,
                    "expected_sha256": expected_hash,
                    "actual_sha256": None,
                }
            )
            continue
        digest = hashlib.sha256()
        with source_path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        actual_hash = digest.hexdigest()
        if actual_hash != expected_hash:
            mismatches.append(
                {
                    "source": relative_path,
                    "expected_sha256": expected_hash,
                    "actual_sha256": actual_hash,
                }
            )
    return mismatches