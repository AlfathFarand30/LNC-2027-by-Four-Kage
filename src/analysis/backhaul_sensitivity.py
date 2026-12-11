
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


# =========================================================
# EXPERIMENT CONFIGURATION
# =========================================================

BACKHAUL_INCREASE = Decimal("1.50")

BRANCH_PORTS = {
    "PGD",
    "LSJ",
    "TRB",
    "KRT",
    "TMT",
    "SRD",
}

WESTERN_HUBS = {
    "BNR",
    "TKU",
    "TSM",
}

BNR_WESTBOUND_DESTINATIONS = {
    "TKU",
    "TSM",
}


# =========================================================
# BACKHAUL IDENTIFICATION
# =========================================================

def is_backhaul_record(record: Any) -> bool:

    branch_to_west = (
        record.origin in BRANCH_PORTS
        and record.destination in WESTERN_HUBS
    )

    bnr_to_west = (
        record.origin == "BNR"
        and record.destination in BNR_WESTBOUND_DESTINATIONS
    )

    return branch_to_west or bnr_to_west


# =========================================================
# BACKHAUL SCENARIO GENERATOR
# =========================================================

def create_backhaul_scenario(
    snapshot: Any,
) -> tuple[Any, list[dict[str, Any]]]:

    new_records = []
    changed_records = []

    for record in snapshot.demand_records:

        original_demand = Decimal(
            str(record.demand_teu_per_week)
        )

        if is_backhaul_record(record):

            increased_demand = (
                original_demand * BACKHAUL_INCREASE
            ).quantize(
                Decimal("1"),
                rounding=ROUND_HALF_UP,
            )

            new_record = replace(
                record,
                demand_teu_per_week=float(increased_demand),
            )

            changed_records.append(
                {
                    "origin": record.origin,
                    "destination": record.destination,
                    "original": float(original_demand),
                    "scenario": float(increased_demand),
                    "increase": float(
                        increased_demand - original_demand
                    ),
                    "source_status": record.source_status,
                }
            )

        else:
            new_record = record

        new_records.append(new_record)

    scenario_snapshot = replace(
        snapshot,
        demand_records=tuple(new_records),
    )

    # -----------------------------------------------------
    # VALIDATION
    # -----------------------------------------------------

    if len(scenario_snapshot.demand_records) != len(
        snapshot.demand_records
    ):
        raise ValueError(
            "Demand record count changed unexpectedly."
        )

    for old, new in zip(
        snapshot.demand_records,
        scenario_snapshot.demand_records,
    ):

        if (
            old.origin != new.origin
            or old.destination != new.destination
        ):
            raise ValueError(
                "OD pair identity changed unexpectedly."
            )

        if old.source_status != new.source_status:
            raise ValueError(
                "Demand source status changed unexpectedly."
            )

        if not is_backhaul_record(old):

            if (
                old.demand_teu_per_week
                != new.demand_teu_per_week
            ):
                raise ValueError(
                    "A non-backhaul demand cell was modified: "
                    f"{old.origin} -> {old.destination}"
                )

    return scenario_snapshot, changed_records


# =========================================================
# KPI EXTRACTION
# =========================================================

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


# =========================================================
# MAIN EXPERIMENT
# =========================================================

def main() -> None:

    print_section(
        "KPNB - EXPERIMENT 3: BACKHAUL DEMAND SENSITIVITY"
    )

    base_snapshot = load_processed_snapshot()

    original_total = sum(
        record.demand_teu_per_week
        for record in base_snapshot.demand_records
    )

    print(
        f"Original total demand: "
        f"{original_total:,.0f} TEU/week"
    )

    if original_total != 828:
        raise ValueError(
            "Original demand does not match "
            "the expected 828 TEU/week."
        )

    # -----------------------------------------------------
    # 1. CREATE BACKHAUL SCENARIO
    # -----------------------------------------------------

    scenario_snapshot, changed_records = (
        create_backhaul_scenario(base_snapshot)
    )

    scenario_total = sum(
        record.demand_teu_per_week
        for record in scenario_snapshot.demand_records
    )

    total_increase = scenario_total - original_total

    print_section(
        "BACKHAUL DEMAND MODIFICATION"
    )

    print(
        f"Backhaul OD cells modified: "
        f"{len(changed_records)}"
    )

    print(
        f"Original total demand: "
        f"{original_total:,.0f} TEU/week"
    )

    print(
        f"Backhaul scenario demand: "
        f"{scenario_total:,.0f} TEU/week"
    )

    print(
        f"Additional demand: "
        f"{total_increase:,.0f} TEU/week"
    )

    print(
        f"Total demand increase: "
        f"{(total_increase / original_total * 100):.2f}%"
    )

    print_section(
        "MODIFIED BACKHAUL OD CELLS"
    )

    print(
        f"{'Origin':<12}"
        f"{'Destination':<15}"
        f"{'Original':>12}"
        f"{'Scenario':>12}"
        f"{'Increase':>12}"
    )

    print("-" * 63)

    for item in changed_records:

        print(
            f"{item['origin']:<12}"
            f"{item['destination']:<15}"
            f"{item['original']:>12,.0f}"
            f"{item['scenario']:>12,.0f}"
            f"{item['increase']:>12,.0f}"
        )

    # -----------------------------------------------------
    # 2. BASE DEMAND BASELINE
    # -----------------------------------------------------

    print_section(
        "BASE DEMAND - BASELINE EVALUATION"
    )

    baseline = evaluate_baseline(base_snapshot)

    print(
        "Baseline cargo carried: "
        f"{baseline.cargo.total_allocated_teu_per_week:,.3f} "
        "TEU/week"
    )

    # -----------------------------------------------------
    # 3. BACKHAUL SCENARIO BASELINE
    # -----------------------------------------------------

    print_section(
        "BACKHAUL +50% - BASELINE EVALUATION"
    )

    backhaul_baseline = evaluate_baseline(
        scenario_snapshot
    )

    print(
        "Baseline cargo carried: "
        f"{backhaul_baseline.cargo.total_allocated_teu_per_week:,.3f} "
        "TEU/week"
    )

    # -----------------------------------------------------
    # 4. BUILD OPTIMIZATION MODEL
    # -----------------------------------------------------

    print_section(
        "BACKHAUL +50% - BUILDING OPTIMIZATION MODEL"
    )

    model = build_optimization_model(
        scenario_snapshot
    )

    print(
        f"Decision variables: "
        f"{len(model.objective):,}"
    )

    print(
        f"Constraints: "
        f"{len(model.constraint_names):,}"
    )

    # -----------------------------------------------------
    # 5. BACKHAUL CONTRIBUTION MAXIMIZATION
    # -----------------------------------------------------

    solution, evaluation, checks = run_scenario(
        "BACKHAUL +50% - CONTRIBUTION MAXIMIZATION",
        scenario_snapshot,
        model,
    )

    # -----------------------------------------------------
    # 6. FINANCIAL RECONCILIATION
    # -----------------------------------------------------

    print_financial_reconciliation(
        "BACKHAUL +50% - CONTRIBUTION MAXIMIZATION",
        solution,
        evaluation,
    )

    # -----------------------------------------------------
    # 7. BASELINE VS OPTIMIZED KPI
    # -----------------------------------------------------

    print_kpi_comparison(
        backhaul_baseline,
        [
            (
                "BACKHAUL +50% OPTIMIZED",
                evaluation,
            )
        ],
    )

    # -----------------------------------------------------
    # 8. BASE DEMAND VS BACKHAUL COMPARISON
    # -----------------------------------------------------

    print_section(
        "EXPERIMENT 3 - BASE VS BACKHAUL COMPARISON"
    )

    print(
        f"{'KPI':<32}"
        f"{'BASE DEMAND':>20}"
        f"{'BACKHAUL +50%':>20}"
    )

    print("-" * 72)

    base_optimized = None
    base_evaluation = None

    if evaluation is not None:

        base_model = build_optimization_model(
            base_snapshot
        )

        base_optimized, base_evaluation, _ = run_scenario(
            "BASE DEMAND - CONTRIBUTION MAXIMIZATION",
            base_snapshot,
            base_model,
        )

    comparison_rows = [
        (
            "Demand (TEU/week)",
            original_total,
            scenario_total,
        ),
        (
            "Baseline cargo (TEU/week)",
            baseline.cargo.total_allocated_teu_per_week,
            backhaul_baseline.cargo.total_allocated_teu_per_week,
        ),
        (
            "Optimized cargo (TEU/week)",
            (
                base_optimized.total_cargo_teu_per_week
                if base_optimized is not None
                else None
            ),
            (
                solution.total_cargo_teu_per_week
                if evaluation is not None
                else None
            ),
        ),
        (
            "Annual contribution (Rp million)",
            (
                base_optimized.maximum_annual_contribution
                if base_optimized is not None
                else None
            ),
            (
                solution.maximum_annual_contribution
                if evaluation is not None
                else None
            ),
        ),
        (
            "Annual CO2 (tons)",
            get_kpi_value(
                base_evaluation,
                "annual_co2_tons",
            ),
            get_kpi_value(
                evaluation,
                "annual_co2_tons",
            ),
        ),
    ]

    for label, base_value, backhaul_value in comparison_rows:

        print(
            f"{label:<32}"
            f"{fmt(base_value, 3):>20}"
            f"{fmt(backhaul_value, 3):>20}"
        )

    # -----------------------------------------------------
    # 9. AUDIT SUMMARY
    # -----------------------------------------------------

    print_section(
        "BACKHAUL SCENARIO - AUDIT SUMMARY"
    )

    if evaluation is None:

        print("Optimization evaluation unavailable.")

    else:

        for check in checks:

            check_name = check[0]
            passed = check[1]

            print(
                f"{check_name:<45}"
                f"{'PASS' if passed else 'FAIL'}"
            )

        print(
            "Overall audit:",
            "PASS" if all(
                check[1] for check in checks
            ) else "FAIL",
        )

    # -----------------------------------------------------
    # 10. ORIGINAL DATA INTEGRITY
    # -----------------------------------------------------

    print_section(
        "ORIGINAL DATA INTEGRITY CHECK"
    )

    final_original_total = sum(
        record.demand_teu_per_week
        for record in base_snapshot.demand_records
    )

    fresh_snapshot = load_processed_snapshot()

    fresh_original_total = sum(
        record.demand_teu_per_week
        for record in fresh_snapshot.demand_records
    )

    original_records_unchanged = (
        base_snapshot.demand_records
        == fresh_snapshot.demand_records
    )

    print(
        f"Original demand remains: "
        f"{final_original_total:,.0f} TEU/week"
    )

    print(
        "Original snapshot unchanged:",
        final_original_total == 828,
    )

    print(
        "Original processed data unchanged:",
        (
            final_original_total == fresh_original_total
            and original_records_unchanged
        ),
    )

    # -----------------------------------------------------
    # 11. FINAL RESULT
    # -----------------------------------------------------

    print_section(
        "EXPERIMENT 3 - BACKHAUL SENSITIVITY COMPLETED"
    )


if __name__ == "__main__":
    main()
