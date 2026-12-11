"""Source-traceable comparisons between calculated KPIs and benchmarks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Iterable

from src.calculations.kpi_calculator import KPIValue, KPICategory


class ComparisonStatus(str, Enum):
    MATCH = "MATCH"
    DIFFERENCE = "DIFFERENCE"
    UNRESOLVED = "UNRESOLVED"


@dataclass(frozen=True)
class KPIBenchmark:
    key: str
    name: str
    category: KPICategory
    unit: str
    value: float
    absolute_tolerance: float | None
    source: str
    notes: str = ""


@dataclass(frozen=True)
class KPIComparison:
    key: str
    name: str
    category: KPICategory
    unit: str
    baseline: float | None
    actual: float | None
    absolute_deviation: float | None
    relative_deviation_pct: float | None
    absolute_tolerance: float | None
    relative_tolerance_pct: float | None
    status: ComparisonStatus
    source: str | None
    notes: str = ""


def _finite(value: float, label: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{label} must be finite.") from error
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite.")
    return result


def compare_kpis(
    actuals: Iterable[KPIValue],
    benchmarks: Iterable[KPIBenchmark],
) -> tuple[KPIComparison, ...]:
    """Compare by key using source-precision absolute tolerances.

    Relative deviation is signed and informational; it is not used as a
    second, universal pass threshold. A zero baseline has no relative
    deviation, so classification uses the absolute tolerance only.
    """
    actual_by_key: dict[str, KPIValue] = {}
    for actual in actuals:
        if actual.key in actual_by_key:
            raise ValueError(f"Duplicate calculated KPI {actual.key!r}.")
        actual_by_key[actual.key] = actual

    benchmark_by_key: dict[str, KPIBenchmark] = {}
    for benchmark in benchmarks:
        if benchmark.key in benchmark_by_key:
            raise ValueError(f"Duplicate KPI benchmark {benchmark.key!r}.")
        benchmark_by_key[benchmark.key] = benchmark

    ordered_keys = list(benchmark_by_key)
    ordered_keys.extend(
        key for key in actual_by_key if key not in benchmark_by_key
    )
    comparisons: list[KPIComparison] = []
    for key in ordered_keys:
        benchmark = benchmark_by_key.get(key)
        actual = actual_by_key.get(key)

        if benchmark is None:
            assert actual is not None
            actual_value = (
                None
                if actual.value is None
                else _finite(actual.value, f"Actual KPI {key}")
            )
            comparisons.append(
                KPIComparison(
                    key=key,
                    name=actual.name,
                    category=actual.category,
                    unit=actual.unit,
                    baseline=None,
                    actual=actual_value,
                    absolute_deviation=None,
                    relative_deviation_pct=None,
                    absolute_tolerance=None,
                    relative_tolerance_pct=None,
                    status=ComparisonStatus.UNRESOLVED,
                    source=None,
                    notes="No official benchmark is published for this KPI.",
                )
            )
            continue

        baseline_value = _finite(benchmark.value, f"Benchmark {key}")
        tolerance = benchmark.absolute_tolerance
        if tolerance is not None:
            tolerance = _finite(tolerance, f"Tolerance for {key}")
            if tolerance < 0:
                raise ValueError(f"Tolerance for {key} cannot be negative.")
        relative_tolerance = (
            None
            if tolerance is None or baseline_value == 0
            else tolerance / abs(baseline_value) * 100
        )
        if actual is None or actual.value is None:
            comparisons.append(
                KPIComparison(
                    key=key,
                    name=benchmark.name,
                    category=benchmark.category,
                    unit=benchmark.unit,
                    baseline=baseline_value,
                    actual=None,
                    absolute_deviation=None,
                    relative_deviation_pct=None,
                    absolute_tolerance=tolerance,
                    relative_tolerance_pct=relative_tolerance,
                    status=ComparisonStatus.UNRESOLVED,
                    source=benchmark.source,
                    notes=(benchmark.notes + " " if benchmark.notes else "")
                    + "Calculated KPI is missing or not applicable.",
                )
            )
            continue

        if actual.category is not benchmark.category or actual.unit != benchmark.unit:
            raise ValueError(
                f"Calculated KPI {key!r} category/unit does not match its benchmark."
            )
        actual_value = _finite(actual.value, f"Actual KPI {key}")
        absolute_deviation = abs(actual_value - baseline_value)
        relative_deviation = (
            None
            if baseline_value == 0
            else (actual_value - baseline_value) / abs(baseline_value) * 100
        )
        status = (
            ComparisonStatus.UNRESOLVED
            if tolerance is None
            else (
                ComparisonStatus.MATCH
                if absolute_deviation <= tolerance
                else ComparisonStatus.DIFFERENCE
            )
        )
        notes = benchmark.notes
        if tolerance is None:
            notes = (notes + " " if notes else "") + (
                "Source precision or KPI definition does not support a tolerance."
            )
        comparisons.append(
            KPIComparison(
                key=key,
                name=benchmark.name,
                category=benchmark.category,
                unit=benchmark.unit,
                baseline=baseline_value,
                actual=actual_value,
                absolute_deviation=absolute_deviation,
                relative_deviation_pct=relative_deviation,
                absolute_tolerance=tolerance,
                relative_tolerance_pct=relative_tolerance,
                status=status,
                source=benchmark.source,
                notes=notes,
            )
        )
    return tuple(comparisons)