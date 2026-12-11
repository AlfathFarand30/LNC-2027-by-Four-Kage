
from __future__ import annotations

from dataclasses import replace
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

from src.data.processed_loader import load_processed_snapshot
from src.analysis.baseline import evaluate_baseline
from src.optimization.model_builder import build_optimization_model

from src.analysis.scenario_comparison import (
    print_section,
    print_kpi_comparison,
    print_financial_reconciliation,
    run_scenario,
    kpi_map,
    fmt,
)


# ---------------------------------------------------------
# EXPERIMENT CONFIGURATION
# ---------------------------------------------------------

DEMAND_SCENARIOS = [
    ("LOW", Decimal("0.85"), 708),
    ("BASE", Decimal("1.00"), 828),
    ("PEAK", Decimal("1.15"), 953),
]


# ---------------------------------------------------------
# DEMAND SCENARIO GENERATOR
# ---------------------------------------------------------

def create_demand_scenario(
    snapshot: Any,
    factor: Decimal,
    expected_total: int,
    scenario_name: str,
) -> Any:

    new_records = []

    for record in snapshot.demand_records:
        original_demand = Decimal(
            str(record.demand_teu_per_week)
        )

        scaled_demand = (
            original_demand * factor
        ).quantize(
            Decimal("1"),
            rounding=ROUND_HALF_UP,
        )

        new_records.append(
            replace(
                record,
                demand_teu_per_week=float(scaled_demand),
            )
        )

    scenario_snapshot = replace(
        snapshot,
        demand_records=tuple(new_records),
    )

    actual_total = sum(
        record.demand_teu_per_week
        for record in scenario_snapshot.demand_records
    )

    if actual_total != expected_total:
        raise ValueError(
            f"{scenario_name}: expected {expected_total}, "
            f"but generated {actual_total} TEU/week."
        )

    # Ensure source-status information remains unchanged.
    status_preserved = all(
        old.source_status == new.source_status
        for old, new in zip(
            snapshot.demand_records,
            scenario_snapshot.demand_records,
        )
    )

    if not status_preserved:
        raise ValueError(
            f"{scenario_name}: demand source status changed."
        )

    return scenario_snapshot


# ---------------------------------------------------------
# KPI EXTRACTION
# ---------------------------------------------------------

def get_kpi_value(
    evaluation: Any | None,
    key: str,
) -> float | None:

    if evaluation is None:
        return None

    item = kpi_map(evaluation).get(key)

    if item is None:
        return None

    return float(item.value)


# ---------------------------------------------------------
# MAIN EXPERIMENT
# ---------------------------------------------------------

def main() -> None:

    print_section(
        "KPNB - EXPERIMENT 1: DEMAND SENSITIVITY ANALYSIS"
    )

    base_snapshot = load_processed_snapshot()

    original_total = sum(
        record.demand_teu_per_week
        for record in base_snapshot.demand_records
    )

    print(f"Original demand: {original_total:,.0f} TEU/week")

    if original_total != 828:
        raise ValueError(
            "Base demand does not match the expected "
            "828 TEU/week."
        )

    results = []

    # -----------------------------------------------------
    # Run each demand scenario independently.
    # -----------------------------------------------------

    for name, factor, expected_total in DEMAND_SCENARIOS:

        print_section(
            f"EXPERIMENT 1 - {name} DEMAND ({factor * 100}%)"
        )

        # 1. Generate scenario-specific snapshot.
        snapshot = create_demand_scenario(
            base_snapshot,
            factor,
            expected_total,
            name,
        )

        total_demand = sum(
            record.demand_teu_per_week
            for record in snapshot.demand_records
        )

        print(
            f"Scenario demand: "
            f"{total_demand:,.0f} TEU/week"
        )

        # 2. Evaluate baseline using the same demand scenario.
        print_section(f"{name} - BASELINE EVALUATION")

        baseline = evaluate_baseline(snapshot)

        print("Baseline evaluation completed.")

        print(
            "Baseline cargo carried: "
            f"{baseline.cargo.total_allocated_teu_per_week:,.3f} "
            "TEU/week"
        )

        # 3. Build a new optimization model for this snapshot.
        print_section(f"{name} - BUILDING OPTIMIZATION MODEL")

        model = build_optimization_model(snapshot)

        print(
            f"Decision variables: {len(model.objective):,}"
        )

        print(
            f"Constraints: {len(model.constraint_names):,}"
        )

        # 4. Optimize annual contribution.
        solution, evaluation, checks = run_scenario(
            f"{name} - CONTRIBUTION MAXIMIZATION",
            snapshot,
            model,
        )

        # 5. Financial reconciliation.
        print_financial_reconciliation(
            f"{name} - CONTRIBUTION MAXIMIZATION",
            solution,
            evaluation,
        )

        # 6. Compare scenario optimization against
        #    its own scenario-specific baseline.
        print_kpi_comparison(
            baseline,
            [
                (
                    f"{name} OPTIMIZED",
                    evaluation,
                )
            ],
        )

        # 7. Store results for final summary.
        results.append(
            {
                "name": name,
                "demand": total_demand,
                "baseline": baseline,
                "solution": solution,
                "evaluation": evaluation,
                "checks": checks,
            }
        )

    # -----------------------------------------------------
    # FINAL CROSS-SCENARIO COMPARISON
    # -----------------------------------------------------

    print_section(
        "EXPERIMENT 1 - FINAL DEMAND SCENARIO COMPARISON"
    )

    print(
        f"{'Scenario':<12}"
        f"{'Demand':>12}"
        f"{'Cargo':>12}"
        f"{'Unserved':>12}"
        f"{'Contribution':>20}"
        f"{'CO2 tons/year':>18}"
        f"{'Audit':>12}"
    )

    print("-" * 98)

    for result in results:

        solution = result["solution"]
        evaluation = result["evaluation"]
        checks = result["checks"]

        if evaluation is None:

            print(
                f"{result['name']:<12}"
                f"{result['demand']:>12,.0f}"
                f"{'-':>12}"
                f"{'-':>12}"
                f"{'-':>20}"
                f"{'-':>18}"
                f"{'NO SOLUTION':>12}"
            )

            continue

        cargo = float(
            solution.total_cargo_teu_per_week
        )

        unserved = result["demand"] - cargo

        contribution = float(
            solution.maximum_annual_contribution
        )

        co2 = get_kpi_value(
            evaluation,
            "annual_co2_tons",
        )

        audit_pass = all(
            check[1]
            for check in checks
        )

        print(
            f"{result['name']:<12}"
            f"{result['demand']:>12,.0f}"
            f"{cargo:>12,.3f}"
            f"{unserved:>12,.3f}"
            f"{contribution:>20,.3f}"
            f"{fmt(co2, 3):>18}"
            f"{('PASS' if audit_pass else 'FAIL'):>12}"
        )

    # -----------------------------------------------------
    # INTEGRITY CHECK
    # -----------------------------------------------------

    print_section("ORIGINAL DATA INTEGRITY CHECK")

    final_original_total = sum(
        record.demand_teu_per_week
        for record in base_snapshot.demand_records
    )

    print(
        f"Original demand remains: "
        f"{final_original_total:,.0f} TEU/week"
    )

    print(
        "Original snapshot unchanged:",
        final_original_total == 828,
    )

    print_section(
        "EXPERIMENT 1 - DEMAND SENSITIVITY COMPLETED"
    )


if __name__ == "__main__":
    main()
