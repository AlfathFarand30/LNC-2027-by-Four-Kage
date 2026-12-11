from __future__ import annotations

import math

from src.data.processed_loader import load_processed_snapshot
from src.calculations.models import CargoAllocationPolicy
from src.optimization.alternatives import generate_service_alternatives
from src.optimization.model_builder import build_optimization_model
from src.optimization.solver import solve_optimization_model
from src.analysis.optimized import evaluate_optimized_solution
from src.analysis.scenario_comparison import audit_solution


TRANSIT_LIMITS = (14.5, 13.0, 12.0, 11.0)


def money(value: float) -> str:
    return f"{value:,.3f}"


def run_transit_scenario(snapshot, transit_limit: float) -> dict:
    policy = CargoAllocationPolicy(
        maximum_one_way_transit_days=transit_limit
    )

    alternatives = generate_service_alternatives(
        snapshot,
        policy=policy,
    )

    model = build_optimization_model(
        snapshot,
        alternatives=alternatives,
    )

    solution = solve_optimization_model(
        model,
        time_limit_seconds=300.0,
        mip_relative_gap=0.01,
    )

    if not solution.success or not solution.feasible:
        raise RuntimeError(
            f"Transit {transit_limit} days did not produce "
            f"a feasible solution: {solution.message}"
        )

    evaluation = evaluate_optimized_solution(
        snapshot,
        model,
        solution,
    )

    financial = evaluation.financial

    # Common mandatory audit
    checks = audit_solution(
        snapshot,
        solution,
        evaluation,
    )

    failed_checks = [
        (name, message)
        for name, passed, message in checks
        if not passed
    ]

    # Additional scenario-specific transit audit
    alternative_lookup = {
        item.alternative_id: item
        for item in alternatives.alternatives
    }

    selected_transit = []

    for selected in solution.selected_alternatives:
        alternative = alternative_lookup.get(
            selected.alternative_id
        )

        if alternative is None:
            raise RuntimeError(
                f"Alternative not found: {selected.alternative_id}"
            )

        selected_transit.append(
            alternative.one_way_transit_days
        )

    transit_pass = all(
        days <= transit_limit + 1e-9
        for days in selected_transit
    )

    if not transit_pass:
        failed_checks.append(
            (
                "Scenario transit limit",
                f"Maximum actual transit: {max(selected_transit):.3f} days",
            )
        )

    # Solver-evaluator financial reconciliation
    reconciliation_pass = math.isclose(
        financial.annual_contribution_million_idr,
        solution.maximum_annual_contribution,
        rel_tol=1e-9,
        abs_tol=1e-5,
    )

    if not reconciliation_pass:
        failed_checks.append(
            (
                "Financial reconciliation",
                "Solver and evaluator contribution do not match",
            )
        )

    if failed_checks:
        for name, message in failed_checks:
            print(f"FAILED: {name} - {message}")

        raise RuntimeError(
            f"Audit failed for transit limit {transit_limit}"
        )

    return {
        "limit": transit_limit,
        "alternatives_generated": len(alternatives.alternatives),
        "alternatives_rejected": len(alternatives.rejected),
        "solution": solution,
        "evaluation": evaluation,
        "financial": financial,
        "max_transit": max(selected_transit, default=0.0),
        "audit_pass": True,
        "reconciliation_pass": reconciliation_pass,
    }


def main() -> None:
    print("=" * 100)
    print("KPNB - EXPERIMENT 5: TRANSIT COST DECOMPOSITION")
    print("=" * 100)

    snapshot = load_processed_snapshot()
    original_demand = sum(
        float(record.demand_teu_per_week)
        for record in snapshot.demand_records
    )

    print(f"Original demand: {original_demand:,.0f} TEU/week")
    print("Evaluating transit limits:", TRANSIT_LIMITS)

    results = []

    for limit in TRANSIT_LIMITS:
        print(f"\nRunning transit limit: {limit} days...")

        result = run_transit_scenario(snapshot, limit)
        results.append(result)

        f = result["financial"]
        solution = result["solution"]

        print(
            f"  Status: {solution.status_label}"
            f" | Audit: PASS"
            f" | Reconciliation: PASS"
        )
        print(
            f"  Cargo: {solution.total_cargo_teu_per_week:,.2f} TEU/week"
            f" | Revenue: Rp {money(f.annual_revenue_million_idr)} million"
            f" | Contribution: Rp {money(f.annual_contribution_million_idr)} million"
        )
        print(
            f"  Fleet cost: Rp {money(f.annual_fleet_cost_million_idr)} million"
            f" | Fuel cost: Rp {money(f.annual_fuel_cost_million_idr)} million"
        )

    reference = results[0]
    ref_financial = reference["financial"]

    print("\n" + "=" * 100)
    print("A. ANNUAL FINANCIAL COST BREAKDOWN")
    print("Unit: Rp million/year")
    print("=" * 100)

    components = [
        ("Revenue", "annual_revenue_million_idr"),
        ("Fleet cost", "annual_fleet_cost_million_idr"),
        ("Fuel cost", "annual_fuel_cost_million_idr"),
        ("Port-call cost", "annual_port_call_cost_million_idr"),
        ("Handling cost", "annual_handling_cost_million_idr"),
        (
            "Transshipment surcharge",
            "annual_transshipment_surcharge_million_idr",
        ),
        (
            "Total handling + transshipment",
            "annual_total_handling_transshipment_million_idr",
        ),
        (
            "Total operating cost",
            "annual_total_operating_cost_million_idr",
        ),
        (
            "Annual contribution",
            "annual_contribution_million_idr",
        ),
    ]

    header = (
        f"{'Component':<38}"
        + "".join(f"{r['limit']:>16.1f}d" for r in results)
    )
    print(header)
    print("-" * len(header))

    for label, field in components:
        line = f"{label:<38}"
        for result in results:
            value = getattr(result["financial"], field)
            line += f"{value:>17,.3f}"
        print(line)

    print("\n" + "=" * 100)
    print("B. COST AND CONTRIBUTION CHANGE VS 14.5-DAY SCENARIO")
    print("Unit: Rp million/year")
    print("=" * 100)

    delta_components = [
        ("Revenue", "annual_revenue_million_idr"),
        ("Fleet cost", "annual_fleet_cost_million_idr"),
        ("Fuel cost", "annual_fuel_cost_million_idr"),
        ("Port-call cost", "annual_port_call_cost_million_idr"),
        ("Handling cost", "annual_handling_cost_million_idr"),
        (
            "Transshipment surcharge",
            "annual_transshipment_surcharge_million_idr",
        ),
        (
            "Total handling + transshipment",
            "annual_total_handling_transshipment_million_idr",
        ),
        (
            "Total operating cost",
            "annual_total_operating_cost_million_idr",
        ),
        (
            "Annual contribution",
            "annual_contribution_million_idr",
        ),
    ]

    print(f"{'Component':<38}{'14.5d reference':>20}", end="")
    for result in results[1:]:
        print(f"{result['limit']:>17.1f}d", end="")
    print()
    print("-" * 100)

    for label, field in delta_components:
        ref_value = getattr(ref_financial, field)
        print(f"{label:<38}{0.0:>20,.3f}", end="")

        for result in results[1:]:
            value = getattr(result["financial"], field)
            delta = value - ref_value
            print(f"{delta:>17,.3f}", end="")

        print()

    print("\n" + "=" * 100)
    print("C. CONTRIBUTION CHANGE RECONCILIATION")
    print("=" * 100)

    for result in results:
        f = result["financial"]

        revenue = f.annual_revenue_million_idr
        operating_cost = f.annual_total_operating_cost_million_idr
        contribution = f.annual_contribution_million_idr

        calculated = revenue - operating_cost
        difference = contribution - calculated

        print(
            f"{result['limit']:>5.1f} days | "
            f"Revenue - Operating Cost = {money(calculated)} | "
            f"Reported contribution = {money(contribution)} | "
            f"Difference = {difference:.8f}"
        )

    print("\n" + "=" * 100)
    print("D. SELECTED SERVICE AND FLEET CONFIGURATION")
    print("=" * 100)

    for result in results:
        solution = result["solution"]

        print(f"\nTRANSIT LIMIT: {result['limit']:.1f} DAYS")

        print(
            f"Maximum actual transit: "
            f"{result['max_transit']:.3f} days"
        )

        print(
            f"Alternatives generated: "
            f"{result['alternatives_generated']} | "
            f"Rejected: {result['alternatives_rejected']}"
        )

        for service in solution.selected_alternatives:
            print(
                f"  {service.route_code}: "
                f"{service.vessel_type}, "
                f"{service.speed_kn:.1f} kn, "
                f"{service.frequency_round_trips_per_week} RT/week, "
                f"{service.vessels_required} vessels"
            )

    print("\n" + "=" * 100)
    print("E. FINAL VALIDATION")
    print("=" * 100)

    for result in results:
        print(
            f"{result['limit']:>5.1f} days | "
            f"Feasible: PASS | "
            f"Mandatory audit: PASS | "
            f"Transit audit: PASS | "
            f"Financial reconciliation: PASS"
        )

    reloaded_snapshot = load_processed_snapshot()
    reloaded_demand = sum(
        float(record.demand_teu_per_week)
        for record in reloaded_snapshot.demand_records
    )

    data_unchanged = (
        math.isclose(original_demand, reloaded_demand, abs_tol=1e-9)
        and snapshot.source_hashes == reloaded_snapshot.source_hashes
    )

    print(f"\nSource data unchanged: {'PASS' if data_unchanged else 'FAIL'}")

    if not data_unchanged:
        raise RuntimeError("Source data integrity validation failed")

    print("\nEXPERIMENT 5 - TRANSIT COST DECOMPOSITION COMPLETED")


if __name__ == "__main__":
    main()
