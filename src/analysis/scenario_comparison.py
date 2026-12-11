
from __future__ import annotations

from dataclasses import asdict, is_dataclass, replace
from typing import Any

import numpy as np
from scipy.optimize import LinearConstraint
from scipy.sparse import csr_matrix, vstack

from src.data.processed_loader import load_processed_snapshot
from src.analysis.baseline import evaluate_baseline
from src.analysis.optimized import evaluate_optimized_solution
from src.optimization.model_builder import build_optimization_model
from src.optimization.solver import solve_optimization_model


TOLERANCE = 1e-6
MAX_TRANSIT_DAYS = 14.5

KPI_DISPLAY_ORDER = [
    "transported_cargo_teu_per_week",
    "unserved_demand_teu_per_week",
    "demand_fulfillment_pct",
    "slot_utilization_total_pct",
    "annual_revenue_billion_idr",
    "annual_fleet_cost_billion_idr",
    "annual_fuel_cost_billion_idr",
    "annual_port_call_cost_billion_idr",
    "annual_handling_transshipment_billion_idr",
    "annual_operating_cost_billion_idr",
    "annual_contribution_billion_idr",
    "annual_transported_teu",
    "cost_per_teu_million_idr",
    "annual_fuel_tons",
    "annual_co2_tons",
    "co2_intensity_kg_per_teu_km",
]


def kpi_map(evaluation: Any) -> dict[str, Any]:
    return {
        item.key: item
        for item in evaluation.kpis
    }


def fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "-"

    if isinstance(value, (int, float, np.number)):
        return f"{float(value):,.{digits}f}"

    return str(value)


def print_section(title: str) -> None:
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)


def build_full_demand_model(model: Any) -> tuple[Any, float]:
    """
    Create a copy of the original model with one additional constraint:
    total allocated cargo must equal total network demand.
    """

    cargo_indices = list(model.cargo_variables.values())

    if not cargo_indices:
        raise ValueError(
            "The optimization model contains no cargo variables."
        )

    total_demand = sum(
        float(od.demand_teu_per_week)
        for od in model.cargo_paths.od_path_sets
    )

    variable_count = len(model.objective)

    original_matrix = csr_matrix(model.constraint_matrix)

    full_demand_row = csr_matrix(
        (
            np.ones(len(cargo_indices), dtype=float),
            (
                np.zeros(len(cargo_indices), dtype=int),
                cargo_indices,
            ),
        ),
        shape=(1, variable_count),
    )

    combined_matrix = vstack(
        [original_matrix, full_demand_row],
        format="csr",
    )

    original_lb = np.asarray(
        model.constraints.lb,
        dtype=float,
    )

    original_ub = np.asarray(
        model.constraints.ub,
        dtype=float,
    )

    combined_lb = np.append(original_lb, total_demand)
    combined_ub = np.append(original_ub, total_demand)

    combined_constraints = LinearConstraint(
        combined_matrix,
        combined_lb,
        combined_ub,
    )

    combined_names = (
        tuple(model.constraint_names)
        + ("total_demand_fulfillment_100pct",)
    )

    full_model = replace(
        model,
        constraints=combined_constraints,
        constraint_matrix=combined_matrix,
        constraint_names=combined_names,
    )

    return full_model, total_demand


def audit_solution(
    snapshot: Any,
    solution: Any,
    evaluation: Any,
) -> list[tuple[str, bool, str]]:

    checks: list[tuple[str, bool, str]] = []

    checks.append(
        (
            "Solver feasibility",
            bool(solution.feasible),
            solution.status_label,
        )
    )

    # 1. Capacity constraints.
    violations = evaluation.capacity.violations

    checks.append(
        (
            "Service-leg / directed-leg / transfer-yard capacity",
            len(violations) == 0,
            f"{len(violations)} violation(s)",
        )
    )

    # 2. Port fulfillment requirements.
    values = kpi_map(evaluation)

    fulfillment_pass = True
    fulfillment_messages = []

    for port in snapshot.ports:
        code = port.port_code
        key = f"port_fulfillment.{code}"

        item = values.get(key)
        actual = None if item is None else item.value

        minimum = 95.0 if port.is_3tp else 90.0

        passed = (
            actual is not None
            and float(actual) >= minimum - TOLERANCE
        )

        fulfillment_pass = fulfillment_pass and passed

        fulfillment_messages.append(
            f"{code}: {fmt(actual, 2)}% / {minimum:.0f}%"
        )

    checks.append(
        (
            "Minimum port demand fulfillment",
            fulfillment_pass,
            "; ".join(fulfillment_messages),
        )
    )

    # 3. Minimum port calls.
    calls_pass = True
    calls_messages = []

    for port in snapshot.ports:
        code = port.port_code
        key = f"port_calls.{code}"

        item = values.get(key)
        actual = None if item is None else item.value

        minimum = float(port.minimum_calls_per_week)

        passed = (
            actual is not None
            and float(actual) >= minimum - TOLERANCE
        )

        calls_pass = calls_pass and passed

        calls_messages.append(
            f"{code}: {fmt(actual, 2)} / {fmt(minimum, 2)}"
        )

    checks.append(
        (
            "Minimum weekly port calls",
            calls_pass,
            "; ".join(calls_messages),
        )
    )

    # 4. Maximum one-way transit time.
    transit_pass = True
    transit_messages = []

    for schedule in evaluation.schedules:
        actual = float(schedule.one_way_transit_days)

        passed = actual <= MAX_TRANSIT_DAYS + TOLERANCE
        transit_pass = transit_pass and passed

        transit_messages.append(
            f"{schedule.route_code}: {actual:.3f} days"
        )

    checks.append(
        (
            "Maximum one-way transit time",
            transit_pass,
            "; ".join(transit_messages),
        )
    )

    # 5. Fleet availability and charter limits.
    fleet_cost_lookup = {
        item.vessel_type: item
        for item in snapshot.fleet_costs
    }

    fleet_pass = True
    fleet_messages = []

    allocation_lookup = {
        item.vessel_type: item
        for item in solution.fleet_allocations
    }

    for vessel_type, fleet_data in fleet_cost_lookup.items():
        allocation = allocation_lookup.get(vessel_type)

        owned_active = (
            0 if allocation is None else int(allocation.owned_active)
        )
        chartered = (
            0 if allocation is None else int(allocation.chartered)
        )
        laid_up = (
            0 if allocation is None else int(allocation.owned_laid_up)
        )

        owned_limit = int(fleet_data.owned_fleet_count)
        charter_limit = int(fleet_data.maximum_charter_count)

        owned_ok = (
            owned_active >= 0
            and laid_up >= 0
            and owned_active + laid_up == owned_limit
        )

        charter_ok = (
            0 <= chartered <= charter_limit
        )

        passed = owned_ok and charter_ok
        fleet_pass = fleet_pass and passed

        fleet_messages.append(
            f"{vessel_type}: owned {owned_active}+{laid_up}/{owned_limit}, "
            f"charter {chartered}/{charter_limit}"
        )

    checks.append(
        (
            "Owned fleet and charter availability",
            fleet_pass,
            "; ".join(fleet_messages),
        )
    )

    # 6. Route-vessel restrictions.
    route_lookup = {
        route.route_code: route
        for route in evaluation.routes
    }

    route_pass = True
    route_messages = []

    for selected in solution.selected_alternatives:
        route_code = selected.route_code
        vessel_type = selected.vessel_type

        route = route_lookup.get(route_code)

        if route is None:
            route_pass = False
            route_messages.append(
                f"{route_code}: missing route analysis"
            )
            continue

        valid = True

        if route_code in ("R4", "R8") and vessel_type not in ("S", "M"):
            valid = False

        if (
            vessel_type == "L"
            and "TRB" in route.service_stop_sequence
        ):
            valid = False

        route_pass = route_pass and valid

        route_messages.append(
            f"{route_code}/{vessel_type}: "
            f"{'valid' if valid else 'invalid'}"
        )

    checks.append(
        (
            "Route and vessel restrictions",
            route_pass,
            "; ".join(route_messages),
        )
    )

    return checks


def print_solution_details(
    label: str,
    snapshot: Any,
    solution: Any,
    evaluation: Any,
    checks: list[tuple[str, bool, str]],
) -> None:

    print_section(f"{label} - SOLUTION DETAILS")

    print(f"Solver status       : {solution.status_label}")
    print(f"Solver message      : {solution.message}")
    print(f"Objective value     : {fmt(solution.objective_value, 6)}")

    print(
        "Annual contribution: Rp "
        f"{fmt(solution.maximum_annual_contribution, 3)} million"
    )

    print(
        "Cargo carried      : "
        f"{fmt(solution.total_cargo_teu_per_week, 3)} TEU/week"
    )

    print("\nSELECTED ROUTES")

    if not solution.selected_alternatives:
        print("No selected routes.")
    else:
        print(
            f"{'Route':<10}"
            f"{'Vessel':<10}"
            f"{'Speed':>12}"
            f"{'Frequency':>16}"
            f"{'Ships':>10}"
        )

        for item in solution.selected_alternatives:
            print(
                f"{item.route_code:<10}"
                f"{item.vessel_type:<10}"
                f"{item.speed_kn:>12.2f}"
                f"{item.frequency_round_trips_per_week:>13} RT/wk"
                f"{item.vessels_required:>10}"
            )

    print("\nFLEET ALLOCATION")

    print(
        f"{'Type':<10}"
        f"{'Owned active':>15}"
        f"{'Chartered':>13}"
        f"{'Owned laid up':>17}"
    )

    for item in solution.fleet_allocations:
        print(
            f"{item.vessel_type:<10}"
            f"{item.owned_active:>15}"
            f"{item.chartered:>13}"
            f"{item.owned_laid_up:>17}"
        )

    print("\nPORT FULFILLMENT AND CALLS")

    values = kpi_map(evaluation)

    print(
        f"{'Port':<10}"
        f"{'Fulfillment':>16}"
        f"{'Minimum':>12}"
        f"{'Calls/week':>14}"
        f"{'Min calls':>12}"
    )

    for port in sorted(snapshot.ports, key=lambda item: item.port_code):
        code = port.port_code

        fulfillment_item = values.get(
            f"port_fulfillment.{code}"
        )
        calls_item = values.get(
            f"port_calls.{code}"
        )

        fulfillment = (
            None if fulfillment_item is None else fulfillment_item.value
        )
        calls = (
            None if calls_item is None else calls_item.value
        )

        minimum_fulfillment = 95.0 if port.is_3tp else 90.0

        print(
            f"{code:<10}"
            f"{fmt(fulfillment, 2):>16}"
            f"{minimum_fulfillment:>11.1f}%"
            f"{fmt(calls, 2):>14}"
            f"{fmt(port.minimum_calls_per_week, 2):>12}"
        )

    print("\nCAPACITY BOTTLENECKS")

    service_loads = sorted(
        evaluation.capacity.service_leg_loads,
        key=lambda item: item.utilization_of_nominal_capacity,
        reverse=True,
    )

    print(
        f"{'Route / leg':<30}"
        f"{'Load':>12}"
        f"{'Allowable':>14}"
        f"{'Nominal util.':>17}"
    )

    for item in service_loads[:10]:
        print(
            f"{str(item.service_id):<30}"
            f"{fmt(item.load_teu_per_week, 2):>12}"
            f"{fmt(item.allowable_capacity_teu_per_week, 2):>14}"
            f"{fmt(100 * item.utilization_of_nominal_capacity, 2):>16}%"
        )

    print("\nTRANSFER YARD LOADS")

    for item in evaluation.capacity.transfer_yard_loads:
        utilization = (
            100 * item.transferred_teu_per_week / item.capacity_teu_per_week
            if item.capacity_teu_per_week
            else 0.0
        )

        print(
            f"{item.port_code}: "
            f"{fmt(item.transferred_teu_per_week, 2)} / "
            f"{fmt(item.capacity_teu_per_week, 2)} TEU/week "
            f"({utilization:.2f}%)"
        )

    print("\nMANDATORY CONSTRAINT AUDIT")

    for name, passed, detail in checks:
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}")
        print(f"       {detail}")

    overall_pass = all(item[1] for item in checks)

    print(
        "\nOVERALL RESULT: "
        + ("FEASIBLE" if overall_pass else "INFEASIBLE FOR ASSIGNMENT")
    )


def print_kpi_comparison(
    baseline: Any,
    scenarios: list[tuple[str, Any | None]],
) -> None:

    print_section(
        "BASELINE VS OPTIMIZATION SCENARIOS - KPI COMPARISON"
    )

    baseline_values = kpi_map(baseline)

    scenario_maps = {
        label: (
            None if evaluation is None else kpi_map(evaluation)
        )
        for label, evaluation in scenarios
    }

    keys = list(KPI_DISPLAY_ORDER)

    for key in baseline_values:
        if key not in keys:
            keys.append(key)

    header = f"{'KPI':<43}{'Baseline':>17}"

    for label, _ in scenarios:
        header += f"{label:>20}"

    print(header)
    print("-" * len(header))

    for key in keys:
        base_item = baseline_values.get(key)

        if base_item is None:
            continue

        row = (
            f"{base_item.name:<43}"
            f"{fmt(base_item.value, 3):>17}"
        )

        for label, _ in scenarios:
            values = scenario_maps[label]
            item = None if values is None else values.get(key)

            value = None if item is None else item.value
            row += f"{fmt(value, 3):>20}"

        print(row)


def print_financial_reconciliation(
    label: str,
    solution: Any,
    evaluation: Any | None,
) -> None:
    """
    Display MILP objective components and evaluator financial results.

    All monetary values are expected to be in million IDR per year.
    This function is diagnostic and does not modify either result.
    """

    print_section(f"FINANCIAL RECONCILIATION - {label}")

    if solution is None or evaluation is None:
        print("Skipped: no feasible evaluation.")
        return

    print("\n[MILP OBJECTIVE BREAKDOWN]")

    objective_breakdown = solution.objective_breakdown

    for key, value in objective_breakdown.items():
        if isinstance(value, (int, float, np.number)):
            print(f"{key:45s}: {float(value):,.6f}")
        else:
            print(f"{key:45s}: {value}")

    financial = evaluation.financial

    if is_dataclass(financial):
        financial_data = asdict(financial)
    elif isinstance(financial, dict):
        financial_data = financial
    else:
        financial_data = vars(financial)

    print("\n[EVALUATOR FINANCIAL BREAKDOWN]")

    for key, value in financial_data.items():
        if isinstance(value, (int, float, np.number)):
            print(f"{key:45s}: {float(value):,.6f}")
        else:
            print(f"{key:45s}: {value}")

    print("\n[OBJECTIVE CONSISTENCY CHECK]")

    solver_contribution = float(
        solution.maximum_annual_contribution
    )

    print(
        "MILP maximum annual contribution : "
        f"Rp {solver_contribution:,.6f} million/year"
    )

    print(
        "Solver objective breakdown       : "
        f"Rp {float(objective_breakdown.get('net_annual_contribution', 0.0)):,.6f} "
        "million/year"
    )

    print(
        "Difference between solver values : "
        f"Rp {abs(solver_contribution - float(objective_breakdown.get('net_annual_contribution', 0.0))):,.9f} "
        "million/year"
    )


def run_scenario(
    label: str,
    snapshot: Any,
    model: Any,
) -> tuple[Any, Any | None, list[tuple[str, bool, str]]]:

    print_section(f"RUNNING {label}")

    solution = solve_optimization_model(model)

    print(f"Status  : {solution.status_label}")
    print(f"Feasible: {solution.feasible}")
    print(f"Message : {solution.message}")

    if not solution.feasible:
        print(f"\n{label} has no feasible solution.")
        return solution, None, []

    evaluation = evaluate_optimized_solution(
        snapshot,
        model,
        solution,
    )

    checks = audit_solution(
        snapshot,
        solution,
        evaluation,
    )

    print_solution_details(
        label,
        snapshot,
        solution,
        evaluation,
        checks,
    )

    return solution, evaluation, checks


def main() -> None:
    print_section(
        "KPNB MARITIME OPTIMIZATION - SCENARIO COMPARISON"
    )

    snapshot = load_processed_snapshot()

    print("Processed snapshot loaded successfully.")
    print(f"Number of ports: {len(snapshot.ports)}")

    total_demand = sum(
        float(item.demand_teu_per_week)
        for item in snapshot.demand_records
    )

    print(
        f"Total demand from snapshot records: "
        f"{total_demand:,.3f} TEU/week"
    )

    # 1. Baseline evaluation.
    print_section("EVALUATING BASELINE")

    baseline = evaluate_baseline(snapshot)

    print("Baseline evaluation completed.")

    print(
        "Baseline cargo carried: "
        f"{baseline.cargo.total_allocated_teu_per_week:,.3f} TEU/week"
    )

    # 2. Build the common optimization model.
    print_section("BUILDING OPTIMIZATION MODEL")

    model = build_optimization_model(snapshot)

    print(f"Decision variables : {len(model.objective):,}")
    print(f"Original constraints: {len(model.constraint_names):,}")

    # 3. Alternative 1: contribution maximization.
    solution_1, evaluation_1, checks_1 = run_scenario(
        "ALTERNATIVE 1 - CONTRIBUTION MAXIMIZATION",
        snapshot,
        model,
    )

    # 4. Alternative 2: require 100% total demand fulfillment.
    full_model, full_demand = build_full_demand_model(model)

    print_section("100% DEMAND SCENARIO MODEL")

    print(f"Demand equality target: {full_demand:,.3f} TEU/week")
    print(f"New constraint count : {len(full_model.constraint_names):,}")

    solution_2, evaluation_2, checks_2 = run_scenario(
        "ALTERNATIVE 2 - 100% DEMAND FULFILLMENT",
        snapshot,
        full_model,
    )

    # 5. Reconcile MILP objective and evaluator financial results.
    print_financial_reconciliation(
        "ALTERNATIVE 1",
        solution_1,
        evaluation_1,
    )

    print_financial_reconciliation(
        "ALTERNATIVE 2",
        solution_2,
        evaluation_2,
    )

    # 6. Compare all available KPIs.
    print_kpi_comparison(
        baseline,
        [
            ("ALT 1", evaluation_1),
            ("ALT 2", evaluation_2),
        ],
    )

    # 7. Final scenario summary.
    print_section("FINAL SCENARIO SUMMARY")

    for label, solution, evaluation, checks in [
        ("ALTERNATIVE 1", solution_1, evaluation_1, checks_1),
        ("ALTERNATIVE 2", solution_2, evaluation_2, checks_2),
    ]:
        if evaluation is None:
            print(f"{label}: NO FEASIBLE SOLUTION")
            continue

        passed = all(item[1] for item in checks)

        print(
            f"{label}: "
            f"{'PASS' if passed else 'FAIL'} | "
            f"Routes: {len(solution.selected_alternatives)} | "
            f"Cargo: {solution.total_cargo_teu_per_week:,.3f} TEU/week | "
            f"Contribution: Rp "
            f"{solution.maximum_annual_contribution:,.3f} million/year"
        )

    print_section("EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
