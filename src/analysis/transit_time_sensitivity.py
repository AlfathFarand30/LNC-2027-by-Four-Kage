from __future__ import annotations

from dataclasses import fields, is_dataclass
from typing import Any

from src.data.processed_loader import load_processed_snapshot
from src.calculations.models import CargoAllocationPolicy
from src.optimization.alternatives import generate_service_alternatives
from src.optimization.model_builder import build_optimization_model
from src.optimization.solver import solve_optimization_model
from src.analysis.optimized import evaluate_optimized_solution
from src.analysis.scenario_comparison import (
    audit_solution,
    print_section,
    print_solution_details,
)


TRANSIT_LIMITS = (14.5, 13.0, 12.0, 11.0)
TOLERANCE = 1e-6


def total_demand(snapshot: Any) -> float:
    return sum(
        float(record.demand_teu_per_week)
        for record in snapshot.demand_records
    )


def print_scenario_summary(
    limit: float,
    alternative_count: int,
    rejected_count: int,
    solution: Any | None,
    evaluation: Any | None,
    audit_pass: bool,
) -> None:
    print("\n" + "-" * 105)
    print(f"TRANSIT LIMIT: {limit:g} DAYS")
    print("-" * 105)

    print(f"Generated alternatives : {alternative_count}")
    print(f"Rejected alternatives  : {rejected_count}")

    if solution is None:
        print("Optimization result   : NO FEASIBLE SOLUTION")
        return

    print(f"Solver status          : {solution.status_label}")
    print(f"Feasible               : {solution.feasible}")
    print(
        f"Cargo transported      : "
        f"{solution.total_cargo_teu_per_week:,.3f} TEU/week"
    )

    demand = total_demand(ORIGINAL_SNAPSHOT)
    unserved = max(
        0.0,
        demand - float(solution.total_cargo_teu_per_week),
    )
    fulfillment = (
        float(solution.total_cargo_teu_per_week) / demand * 100.0
        if demand > 0
        else 0.0
    )

    print(f"Unserved demand        : {unserved:,.3f} TEU/week")
    print(f"Demand fulfillment     : {fulfillment:.3f}%")
    print(
        f"Annual contribution    : "
        f"Rp {solution.maximum_annual_contribution:,.3f} million"
    )

    if evaluation is not None:
        financial = evaluation.financial

        revenue = getattr(
            financial,
            "annual_revenue_million_idr",
            None,
        )
        operating_cost = getattr(
            financial,
            "total_operating_cost_million_idr",
            None,
        )
        contribution = getattr(
            financial,
            "annual_contribution_million_idr",
            None,
        )

        if revenue is not None:
            print(f"Annual revenue         : Rp {float(revenue):,.3f} million")
        if operating_cost is not None:
            print(
                f"Total operating cost   : "
                f"Rp {float(operating_cost):,.3f} million"
            )
        if contribution is not None:
            print(
                f"Evaluator contribution: "
                f"Rp {float(contribution):,.3f} million"
            )

    print("\nSelected services:")
    if not solution.selected_alternatives:
        print("  No active services.")
    else:
        for service in solution.selected_alternatives:
            print(
                f"  {service.route_code}: "
                f"{service.vessel_type}, "
                f"{service.speed_kn:g} kn, "
                f"{service.frequency_round_trips_per_week} RT/week, "
                f"{service.vessels_required} vessels"
            )

    print(f"\nScenario audit         : {'PASS' if audit_pass else 'FAIL'}")


def main() -> None:
    global ORIGINAL_SNAPSHOT

    print_section(
        "KPNB - EXPERIMENT 4: TRANSIT TIME SENSITIVITY"
    )

    snapshot = load_processed_snapshot()
    ORIGINAL_SNAPSHOT = snapshot

    original_demand = total_demand(snapshot)
    original_records = snapshot.demand_records
    original_hashes = snapshot.source_hashes

    print(f"Original demand: {original_demand:,.3f} TEU/week")
    print(f"Transit limits : {TRANSIT_LIMITS}")

    results: list[dict[str, Any]] = []

    for limit in TRANSIT_LIMITS:
        print_section(
            f"SCENARIO: MAXIMUM ONE-WAY TRANSIT = {limit:g} DAYS"
        )

        policy = CargoAllocationPolicy(
            maximum_one_way_transit_days=limit
        )

        alternative_result = generate_service_alternatives(
            snapshot,
            policy=policy,
        )

        alternatives = alternative_result.alternatives
        rejected = alternative_result.rejected

        print(f"Feasible alternatives generated: {len(alternatives)}")
        print(f"Rejected alternatives         : {len(rejected)}")

        print("\nRejected alternative breakdown:")
        if not rejected:
            print("  No alternatives rejected.")
        else:
            for item in rejected:
                print(
                    f"  {item.route_code} | "
                    f"{item.vessel_type} | "
                    f"{item.speed_kn:g} kn | "
                    f"{item.reason}"
                )

        if not alternatives:
            print(
                "\nNo service alternatives remain under "
                f"the {limit:g}-day transit limit."
            )

            results.append({
                "limit": limit,
                "alternative_count": 0,
                "rejected_count": len(rejected),
                "solution": None,
                "evaluation": None,
                "audit_pass": False,
            })
            continue

        try:
            model = build_optimization_model(
                snapshot,
                alternatives=alternative_result,
            )
        except Exception as exc:
            print(f"\nMODEL BUILD FAILED: {type(exc).__name__}: {exc}")

            results.append({
                "limit": limit,
                "alternative_count": len(alternatives),
                "rejected_count": len(rejected),
                "solution": None,
                "evaluation": None,
                "audit_pass": False,
            })
            continue

        solution = solve_optimization_model(
            model,
            time_limit_seconds=300.0,
            mip_relative_gap=0.01,
        )

        print(f"\nSolver status : {solution.status_label}")
        print(f"Feasible      : {solution.feasible}")
        print(f"Message       : {solution.message}")

        if not solution.feasible:
            print("No feasible solution for this transit limit.")

            results.append({
                "limit": limit,
                "alternative_count": len(alternatives),
                "rejected_count": len(rejected),
                "solution": solution,
                "evaluation": None,
                "audit_pass": False,
            })
            continue

        try:
            evaluation = evaluate_optimized_solution(
                snapshot,
                model,
                solution,
            )
        except Exception as exc:
            print(
                f"\nEVALUATION FAILED: "
                f"{type(exc).__name__}: {exc}"
            )

            results.append({
                "limit": limit,
                "alternative_count": len(alternatives),
                "rejected_count": len(rejected),
                "solution": solution,
                "evaluation": None,
                "audit_pass": False,
            })
            continue

        checks = audit_solution(
            snapshot,
            solution,
            evaluation,
        )

        # Additional audit: use the actual limit of this scenario,
        # not only the common 14.5-day limit.
        transit_violations = [
            schedule
            for schedule in evaluation.schedules
            if float(schedule.one_way_transit_days)
            > limit + TOLERANCE
        ]

        scenario_transit_pass = not transit_violations

        actual_transit_values = [
            float(schedule.one_way_transit_days)
            for schedule in evaluation.schedules
        ]

        maximum_actual_transit = (
            max(actual_transit_values)
            if actual_transit_values
            else 0.0
        )

        checks.append((
            f"Scenario transit limit ({limit:g} days)",
            scenario_transit_pass,
            (
                f"Maximum actual transit: "
                f"{maximum_actual_transit:.3f} days; "
                f"limit: {limit:g} days"
            ),
        ))

        print_solution_details(
            f"TRANSIT {limit:g} DAYS",
            snapshot,
            solution,
            evaluation,
            checks,
        )

        print(
            f"\nMaximum actual one-way transit: "
            f"{maximum_actual_transit:.3f} days"
        )

        audit_pass = all(check[1] for check in checks)

        print_scenario_summary(
            limit=limit,
            alternative_count=len(alternatives),
            rejected_count=len(rejected),
            solution=solution,
            evaluation=evaluation,
            audit_pass=audit_pass,
        )

        results.append({
            "limit": limit,
            "alternative_count": len(alternatives),
            "rejected_count": len(rejected),
            "solution": solution,
            "evaluation": evaluation,
            "audit_pass": audit_pass,
            "maximum_actual_transit": maximum_actual_transit,
        })

    # ---------------------------------------------------------
    # CROSS-SCENARIO COMPARISON
    # ---------------------------------------------------------

    print_section("TRANSIT TIME SENSITIVITY - COMPARISON")

    print(
        f"{'Limit':>8} | "
        f"{'Alternatives':>12} | "
        f"{'Rejected':>9} | "
        f"{'Cargo TEU/wk':>14} | "
        f"{'Contribution (Rp mn)':>23} | "
        f"{'Max Transit':>12} | "
        f"{'Audit':>8}"
    )
    print("-" * 105)

    for result in results:
        solution = result["solution"]

        if solution is None or not solution.feasible:
            print(
                f"{result['limit']:>7.1f}d | "
                f"{result['alternative_count']:>12} | "
                f"{result['rejected_count']:>9} | "
                f"{'N/A':>14} | "
                f"{'N/A':>23} | "
                f"{'N/A':>12} | "
                f"{'FAIL':>8}"
            )
            continue

        maximum_transit = result.get(
            "maximum_actual_transit",
            0.0,
        )

        print(
            f"{result['limit']:>7.1f}d | "
            f"{result['alternative_count']:>12} | "
            f"{result['rejected_count']:>9} | "
            f"{solution.total_cargo_teu_per_week:>14,.3f} | "
            f"{solution.maximum_annual_contribution:>23,.3f} | "
            f"{maximum_transit:>12.3f} | "
            f"{'PASS' if result['audit_pass'] else 'FAIL':>8}"
        )

    # ---------------------------------------------------------
    # DATA INTEGRITY
    # ---------------------------------------------------------

    print_section("DATA INTEGRITY VALIDATION")

    reloaded_snapshot = load_processed_snapshot()

    demand_unchanged = (
        original_demand == total_demand(reloaded_snapshot)
        and original_records == reloaded_snapshot.demand_records
    )

    hashes_unchanged = (
        original_hashes == reloaded_snapshot.source_hashes
    )

    print(f"Original demand              : {original_demand:,.3f}")
    print(
        f"Reloaded demand              : "
        f"{total_demand(reloaded_snapshot):,.3f}"
    )
    print(
        f"Original demand records same : "
        f"{original_records == reloaded_snapshot.demand_records}"
    )
    print(f"Demand unchanged              : {demand_unchanged}")
    print(f"Source hashes unchanged       : {hashes_unchanged}")

    all_scenarios_audited = all(
        result["audit_pass"]
        for result in results
        if result["solution"] is not None
        and result["solution"].feasible
    )

    all_scenarios_solved = all(
        result["solution"] is not None
        and result["solution"].feasible
        and result["audit_pass"]
        for result in results
    )

    print(
        f"All feasible-solution audits  : "
        f"{'PASS' if all_scenarios_audited else 'FAIL'}"
    )
    print(
        f"All four scenarios feasible  : "
        f"{'YES' if all_scenarios_solved else 'NO'}"
    )
    print(
        f"Data integrity               : "
        f"{'PASS' if demand_unchanged and hashes_unchanged else 'FAIL'}"
    )

    print_section("EXPERIMENT 4 - TRANSIT TIME SENSITIVITY COMPLETED")


if __name__ == "__main__":
    main()
