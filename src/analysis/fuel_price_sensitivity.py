
from __future__ import annotations

from dataclasses import replace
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

BASE_FUEL_PRICE = 11.0  # Rp million/ton

FUEL_PRICE_SCENARIOS = [
    # Initial sensitivity levels
    ("FUEL_M20", -20.0),
    ("FUEL_M10", -10.0),
    ("FUEL_BASE", 0.0),
    ("FUEL_P10", 10.0),
    ("FUEL_P20", 20.0),

    # Break-even refinement
    ("FUEL_BE_1145", 4.0909090909),  # Rp11.45 million/ton
    ("FUEL_BE_1150", 4.5454545455),  # Rp11.50 million/ton
    ("FUEL_BE_1155", 5.0),           # Rp11.55 million/ton
    ("FUEL_BE_EXACT", 4.5788498211), # Rp11.457848212 million/ton (exact break-even)
]

# ---------------------------------------------------------
# FUEL PRICE SCENARIO GENERATOR
# ---------------------------------------------------------

def create_fuel_price_scenario(
    base_snapshot: Any,
    change_percent: float,
    scenario_name: str,
) -> Any:

    original_parameter = (
        base_snapshot.financial_parameters.fuel_price
    )

    new_price = BASE_FUEL_PRICE * (
        1.0 + change_percent / 100.0
    )

    if new_price < 0:
        raise ValueError(
            f"{scenario_name}: fuel price cannot be negative."
        )

    new_parameter = replace(
        original_parameter,
        normalized_value=new_price,
    )

    new_financial_parameters = replace(
        base_snapshot.financial_parameters,
        fuel_price=new_parameter,
    )

    scenario_snapshot = replace(
        base_snapshot,
        financial_parameters=new_financial_parameters,
    )

    # Verify the new price.
    actual_price = (
        scenario_snapshot.financial_parameters
        .fuel_price.normalized_value
    )

    if abs(actual_price - new_price) > 1e-9:
        raise ValueError(
            f"{scenario_name}: fuel price mismatch."
        )

    # Verify original snapshot remains unchanged.
    original_price_after = (
        base_snapshot.financial_parameters
        .fuel_price.normalized_value
    )

    if abs(original_price_after - BASE_FUEL_PRICE) > 1e-9:
        raise ValueError(
            f"{scenario_name}: original snapshot was modified."
        )

    # Verify demand remains unchanged.
    original_demand = sum(
        record.demand_teu_per_week
        for record in base_snapshot.demand_records
    )

    scenario_demand = sum(
        record.demand_teu_per_week
        for record in scenario_snapshot.demand_records
    )

    if original_demand != scenario_demand:
        raise ValueError(
            f"{scenario_name}: demand changed unexpectedly."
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
        "KPNB - EXPERIMENT 2: FUEL PRICE SENSITIVITY"
    )

    base_snapshot = load_processed_snapshot()

    original_price = (
        base_snapshot.financial_parameters
        .fuel_price.normalized_value
    )

    original_demand = sum(
        record.demand_teu_per_week
        for record in base_snapshot.demand_records
    )

    print(f"Base fuel price: Rp{original_price:,.2f} million/ton")
    print(f"Base demand: {original_demand:,.0f} TEU/week")

    if abs(original_price - BASE_FUEL_PRICE) > 1e-9:
        raise ValueError(
            "Original fuel price does not match "
            "the expected Rp11 million/ton."
        )

    if original_demand != 828:
        raise ValueError(
            "Base demand does not match 828 TEU/week."
        )

    results = []

    # -----------------------------------------------------
    # Run each fuel price scenario independently.
    # -----------------------------------------------------

    for name, change_percent in FUEL_PRICE_SCENARIOS:

        print_section(
            f"{name} - FUEL PRICE CHANGE ({change_percent:+.1f}%)"
        )

        # 1. Generate scenario-specific snapshot.
        snapshot = create_fuel_price_scenario(
            base_snapshot,
            change_percent,
            name,
        )

        fuel_price = (
            snapshot.financial_parameters
            .fuel_price.normalized_value
        )

        print(
            f"Fuel price: Rp{fuel_price:,.2f} million/ton"
        )

        print(
            f"Demand: "
            f"{sum(r.demand_teu_per_week for r in snapshot.demand_records):,.0f} "
            "TEU/week"
        )

        # 2. Evaluate baseline under the scenario fuel price.
        print_section(f"{name} - BASELINE EVALUATION")

        baseline = evaluate_baseline(snapshot)

        print("Baseline evaluation completed.")

        # 3. Build a new optimization model.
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

        # 6. Compare against scenario-specific baseline.
        print_kpi_comparison(
            baseline,
            [
                (
                    f"{name} OPTIMIZED",
                    evaluation,
                )
            ],
        )

        # 7. Store results.
        results.append(
            {
                "name": name,
                "change_percent": change_percent,
                "fuel_price": fuel_price,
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
        "EXPERIMENT 2 - FINAL FUEL PRICE COMPARISON"
    )

    print(
        f"{'Scenario':<12}"
        f"{'Change':>10}"
        f"{'Fuel Price':>14}"
        f"{'Cargo':>12}"
        f"{'Contribution':>20}"
        f"{'Fuel Cost':>16}"
        f"{'CO2 tons/year':>18}"
        f"{'Audit':>10}"
    )

    print("-" * 112)

    for result in results:

        solution = result["solution"]
        evaluation = result["evaluation"]
        checks = result["checks"]

        if evaluation is None:

            print(
                f"{result['name']:<12}"
                f"{result['change_percent']:>9.1f}%"
                f"{result['fuel_price']:>14.2f}"
                f"{'-':>12}"
                f"{'-':>20}"
                f"{'-':>16}"
                f"{'-':>18}"
                f"{'NO SOLUTION':>10}"
            )

            continue

        cargo = float(
            solution.total_cargo_teu_per_week
        )

        contribution = float(
            solution.maximum_annual_contribution
        )

        fuel_cost = get_kpi_value(
            evaluation,
            "annual_fuel_cost_billion_idr",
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
            f"{result['change_percent']:>9.1f}%"
            f"{result['fuel_price']:>14.2f}"
            f"{cargo:>12,.3f}"
            f"{contribution:>20,.3f}"
            f"{fmt(fuel_cost, 3):>16}"
            f"{fmt(co2, 3):>18}"
            f"{('PASS' if audit_pass else 'FAIL'):>10}"
        )

    # -----------------------------------------------------
    # ORIGINAL DATA INTEGRITY CHECK
    # -----------------------------------------------------

    print_section("ORIGINAL DATA INTEGRITY CHECK")

    final_original_price = (
        base_snapshot.financial_parameters
        .fuel_price.normalized_value
    )

    final_original_demand = sum(
        record.demand_teu_per_week
        for record in base_snapshot.demand_records
    )

    print(
        f"Original fuel price remains: "
        f"Rp{final_original_price:,.2f} million/ton"
    )

    print(
        f"Original demand remains: "
        f"{final_original_demand:,.0f} TEU/week"
    )

    print(
        "Original fuel price unchanged:",
        abs(final_original_price - BASE_FUEL_PRICE) < 1e-9,
    )

    print(
        "Original demand unchanged:",
        final_original_demand == 828,
    )

    print_section(
        "EXPERIMENT 2 - FUEL PRICE SENSITIVITY COMPLETED"
    )


if __name__ == "__main__":
    main()
