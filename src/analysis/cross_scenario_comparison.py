
from __future__ import annotations

import csv
import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from src.data.processed_loader import load_processed_snapshot
from src.analysis.baseline import evaluate_baseline
from src.analysis.optimized import evaluate_optimized_solution
from src.analysis.scenario_comparison import (
    KPI_DISPLAY_ORDER,
    audit_solution,
    build_full_demand_model,
    kpi_map,
)
from src.optimization.model_builder import build_optimization_model
from src.optimization.solver import solve_optimization_model
from src.optimization.alternatives import generate_service_alternatives
from src.calculations.models import CargoAllocationPolicy

from src.analysis.demand_sensitivity import (
    DEMAND_SCENARIOS,
    create_demand_scenario,
)
from src.analysis.fuel_price_sensitivity import (
    FUEL_PRICE_SCENARIOS,
    create_fuel_price_scenario,
)
from src.analysis.backhaul_sensitivity import (
    create_backhaul_scenario,
)
from src.analysis.transit_time_sensitivity import (
    TRANSIT_LIMITS,
)


REPORT_DIR = Path("reports")
TIME_LIMIT_SECONDS = 300.0
MIP_RELATIVE_GAP = 0.01
TOLERANCE = 1e-6


def total_demand(snapshot: Any) -> float:
    return sum(
        float(record.demand_teu_per_week)
        for record in snapshot.demand_records
    )


def serialize(value: Any) -> str:
    if is_dataclass(value):
        value = asdict(value)

    return json.dumps(
        value,
        default=str,
        ensure_ascii=False,
    )


def get_attr(obj: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)

    return default


def object_fields(obj: Any) -> dict[str, Any]:
    if is_dataclass(obj):
        return asdict(obj)

    if hasattr(obj, "__dict__"):
        return vars(obj)

    return {"value": str(obj)}


def kpi_values(evaluation: Any) -> dict[str, Any]:
    result = {}

    for key, item in kpi_map(evaluation).items():
        result[key] = item.value

    return result


def make_scenario_record(
    scenario_id: str,
    category: str,
    parameter: str,
    scenario_type: str,
    snapshot: Any,
    status: str,
    feasible: Any,
    audit_status: str,
    message: str,
    evaluation: Any | None,
    audit_messages: list[str] | None = None,
) -> dict[str, Any]:

    record = {
        "scenario_id": scenario_id,
        "category": category,
        "scenario_parameter": parameter,
        "scenario_type": scenario_type,
        "total_demand_teu_per_week": total_demand(snapshot),
        "solver_status": status,
        "feasible": feasible,
        "audit_status": audit_status,
        "message": message,
        "audit_messages": " | ".join(audit_messages or []),
    }

    if evaluation is not None:
        record.update(kpi_values(evaluation))
    else:
        for key in KPI_DISPLAY_ORDER:
            record[key] = None

    return record



def export_route_configuration(
    scenario_id: str,
    solution: Any | None,
    evaluation: Any,
    route_rows: list[dict[str, Any]],
) -> None:

    # -----------------------------------------------------
    # OPTIMIZED SERVICE ROUTES
    # -----------------------------------------------------

    if solution is not None:
        for service in solution.selected_alternatives:
            route_rows.append({
                "scenario_id": scenario_id,
                "record_type": "service_route",
                "route_code": service.route_code,
                "vessel_type": service.vessel_type,
                "speed_kn": service.speed_kn,
                "frequency_round_trips_per_week":
                    service.frequency_round_trips_per_week,
                "vessels_required": service.vessels_required,
                "source": "optimized_solution",
            })

    # -----------------------------------------------------
    # BASELINE SERVICE ROUTES
    # -----------------------------------------------------

    else:
        routes = evaluation.routes
        schedules = evaluation.schedules

        if not isinstance(routes, (list, tuple)):
            routes = getattr(routes, "routes", [routes])

        if not isinstance(schedules, (list, tuple)):
            schedules = getattr(schedules, "schedules", [schedules])

        schedule_by_route = {}

        for schedule in schedules:
            route_code = get_attr(
                schedule,
                "route_code",
                "code",
            )

            if route_code is not None:
                schedule_by_route[str(route_code)] = schedule

        for route in routes:
            route_code = get_attr(
                route,
                "route_code",
                "code",
                default="UNKNOWN",
            )

            schedule = schedule_by_route.get(str(route_code))

            route_rows.append({
                "scenario_id": scenario_id,
                "record_type": "service_route",
                "route_code": route_code,
                "vessel_type": get_attr(
                    schedule,
                    "vessel_type",
                    default=get_attr(route, "vessel_type"),
                ),
                "speed_kn": get_attr(
                    schedule,
                    "speed_kn",
                    default=get_attr(route, "speed_kn"),
                ),
                "frequency_round_trips_per_week": get_attr(
                    schedule,
                    "frequency_round_trips_per_week",
                    "frequency",
                ),
                "vessels_required": get_attr(
                    schedule,
                    "vessels_required",
                ),
                "source": "baseline_evaluation",
                "route_details": serialize(
                    object_fields(route)
                ),
                "schedule_details": (
                    serialize(object_fields(schedule))
                    if schedule is not None
                    else None
                ),
            })

    # -----------------------------------------------------
    # FLEET ALLOCATIONS
    # -----------------------------------------------------

    fleet_plan = evaluation.fleet_plan

    allocations = get_attr(
        fleet_plan,
        "allocations",
        default=[],
    )

    for allocation in allocations:
        allocation_data = object_fields(allocation)

        route_rows.append({
            "scenario_id": scenario_id,
            "record_type": "fleet_allocation",
            "route_code": None,
            "vessel_type": allocation_data.get("vessel_type"),
            "owned_active": allocation_data.get("owned_active"),
            "chartered": allocation_data.get("chartered"),
            "owned_laid_up": allocation_data.get("owned_laid_up"),
            "source": "fleet_plan",
            "allocation_details": serialize(allocation_data),
        })


    # Export fleet allocation for both baseline and optimized cases.
    fleet_plan = evaluation.fleet_plan
    allocations = get_attr(fleet_plan, "allocations", default=[])

    for allocation in allocations:
        allocation_data = object_fields(allocation)

        route_rows.append({
            "scenario_id": scenario_id,
            "record_type": "fleet_allocation",
            "route_code": None,
            "vessel_type": allocation_data.get("vessel_type"),
            "owned_active": allocation_data.get("owned_active"),
            "chartered": allocation_data.get("chartered"),
            "owned_laid_up": allocation_data.get("owned_laid_up"),
            "source": "fleet_plan",
            "allocation_details": serialize(allocation_data),
        })


def run_optimized_scenario(
    scenario_id: str,
    category: str,
    parameter: str,
    scenario_type: str,
    snapshot: Any,
    master_rows: list[dict[str, Any]],
    route_rows: list[dict[str, Any]],
    custom_alternatives: Any | None = None,
    require_full_demand: bool = False,
    transit_limit: float | None = None,
) -> None:

    print(f"\n{'=' * 85}")
    print(f"SCENARIO: {scenario_id}")
    print(f"Category : {category}")
    print(f"Parameter: {parameter}")
    print(f"Demand   : {total_demand(snapshot):,.3f} TEU/week")
    print("=" * 85)

    try:
        if custom_alternatives is None:
            model = build_optimization_model(snapshot)
        else:
            model = build_optimization_model(
                snapshot,
                alternatives=custom_alternatives,
            )

        if require_full_demand:
            model, required_demand = build_full_demand_model(model)
            print(
                f"100% demand constraint: "
                f"{required_demand:,.3f} TEU/week"
            )

        solution = solve_optimization_model(
            model,
            time_limit_seconds=TIME_LIMIT_SECONDS,
            mip_relative_gap=MIP_RELATIVE_GAP,
        )

        print(f"Solver status: {solution.status_label}")
        print(f"Feasible     : {solution.feasible}")

        if not solution.feasible:
            master_rows.append(
                make_scenario_record(
                    scenario_id,
                    category,
                    parameter,
                    scenario_type,
                    snapshot,
                    solution.status_label,
                    False,
                    "FAIL",
                    solution.message,
                    None,
                    ["No feasible solution"],
                )
            )
            return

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

        # Add scenario-specific transit audit.
        if transit_limit is not None:
            violations = [
                schedule
                for schedule in evaluation.schedules
                if float(schedule.one_way_transit_days)
                > transit_limit + TOLERANCE
            ]

            maximum_transit = max(
                (
                    float(schedule.one_way_transit_days)
                    for schedule in evaluation.schedules
                ),
                default=0.0,
            )

            checks.append((
                f"Transit limit {transit_limit:g} days",
                not violations,
                (
                    f"Maximum actual transit: "
                    f"{maximum_transit:.3f} days"
                ),
            ))

        audit_pass = all(check[1] for check in checks)

        audit_messages = [
            f"{name}: {'PASS' if passed else 'FAIL'} - {message}"
            for name, passed, message in checks
        ]

        print(
            f"Annual contribution: "
            f"Rp {evaluation.financial.annual_contribution_million_idr:,.3f} million"
        )
        print(f"Audit: {'PASS' if audit_pass else 'FAIL'}")

        master_rows.append(
            make_scenario_record(
                scenario_id,
                category,
                parameter,
                scenario_type,
                snapshot,
                solution.status_label,
                solution.feasible,
                "PASS" if audit_pass else "FAIL",
                solution.message,
                evaluation,
                audit_messages,
            )
        )

        export_route_configuration(
            scenario_id,
            solution,
            evaluation,
            route_rows,
        )

    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"

        print(f"SCENARIO ERROR: {message}")

        master_rows.append(
            make_scenario_record(
                scenario_id,
                category,
                parameter,
                scenario_type,
                snapshot,
                "ERROR",
                False,
                "FAIL",
                message,
                None,
                [message],
            )
        )


def run_baseline(
    snapshot: Any,
    master_rows: list[dict[str, Any]],
    route_rows: list[dict[str, Any]],
) -> None:

    print("\n" + "=" * 85)
    print("SCENARIO: BASELINE_REFERENCE")
    print("=" * 85)

    evaluation = evaluate_baseline(snapshot)

    master_rows.append(
        make_scenario_record(
            "BASELINE_REFERENCE",
            "BASELINE",
            "Original network configuration",
            "REFERENCE",
            snapshot,
            "BASELINE",
            "NOT_ASSESSED",
            "REFERENCE_ONLY",
            "Existing baseline evaluation; no optimization audit.",
            evaluation,
        )
    )

    export_route_configuration(
        "BASELINE_REFERENCE",
        None,
        evaluation,
        route_rows,
    )

    print("Baseline evaluation completed.")


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
    fieldnames: list[str],
) -> None:

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )

        writer.writeheader()

        for row in rows:
            writer.writerow(row)


def export_results(
    master_rows: list[dict[str, Any]],
    route_rows: list[dict[str, Any]],
) -> None:

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -----------------------------------------------------
    # MASTER KPI CSV
    # -----------------------------------------------------

    master_fields = [
        "scenario_id",
        "category",
        "scenario_parameter",
        "scenario_type",
        "total_demand_teu_per_week",
        "solver_status",
        "feasible",
        "audit_status",
        "message",
        *KPI_DISPLAY_ORDER,
        "audit_messages",
    ]

    write_csv(
        REPORT_DIR / "cross_scenario_master.csv",
        master_rows,
        master_fields,
    )

    # -----------------------------------------------------
    # ROUTE AND FLEET CONFIGURATION CSV
    # -----------------------------------------------------

    route_fields = [
        "scenario_id",
        "record_type",
        "route_code",
        "vessel_type",
        "speed_kn",
        "frequency_round_trips_per_week",
        "vessels_required",
        "owned_active",
        "chartered",
        "owned_laid_up",
        "source",
        "route_details",
        "schedule_details",
        "allocation_details",
    ]

    write_csv(
        REPORT_DIR / "cross_scenario_routes.csv",
        route_rows,
        route_fields,
    )

    # -----------------------------------------------------
    # SUMMARY CSV
    # -----------------------------------------------------

    summary_fields = [
        "scenario_id",
        "category",
        "scenario_parameter",
        "scenario_type",
        "total_demand_teu_per_week",
        "solver_status",
        "feasible",
        "audit_status",
        "transported_cargo_teu_per_week",
        "unserved_demand_teu_per_week",
        "demand_fulfillment_pct",
        "annual_revenue_billion_idr",
        "annual_operating_cost_billion_idr",
        "annual_contribution_billion_idr",
        "cost_per_teu_million_idr",
        "annual_fuel_tons",
        "annual_co2_tons",
        "co2_intensity_kg_per_teu_km",
        "message",
    ]

    write_csv(
        REPORT_DIR / "cross_scenario_summary.csv",
        master_rows,
        summary_fields,
    )

    print("\nEXPORT COMPLETED")
    print(f"  {REPORT_DIR / 'cross_scenario_master.csv'}")
    print(f"  {REPORT_DIR / 'cross_scenario_routes.csv'}")
    print(f"  {REPORT_DIR / 'cross_scenario_summary.csv'}")


def print_final_summary(master_rows: list[dict[str, Any]]) -> None:

    print("\n" + "=" * 110)
    print("CROSS-SCENARIO MASTER SUMMARY")
    print("=" * 110)

    print(
        f"{'Scenario':<24} "
        f"{'Category':<13} "
        f"{'Cargo':>10} "
        f"{'Contribution (Rp bn)':>22} "
        f"{'Audit':>10}"
    )

    print("-" * 110)

    for row in master_rows:
        cargo = row.get("transported_cargo_teu_per_week")
        contribution = row.get("annual_contribution_billion_idr")

        cargo_text = (
            f"{float(cargo):,.2f}"
            if cargo is not None
            else "N/A"
        )

        contribution_text = (
            f"{float(contribution):,.3f}"
            if contribution is not None
            else "N/A"
        )

        print(
            f"{row['scenario_id']:<24} "
            f"{row['category']:<13} "
            f"{cargo_text:>10} "
            f"{contribution_text:>22} "
            f"{row['audit_status']:>10}"
        )

    print("-" * 110)
    print(f"Total scenarios: {len(master_rows)}")


def main() -> None:

    print("=" * 100)
    print("KPNB - EXPERIMENT 6: CROSS-SCENARIO COMPARISON")
    print("=" * 100)

    snapshot = load_processed_snapshot()

    original_demand = total_demand(snapshot)
    original_records = snapshot.demand_records
    original_hashes = snapshot.source_hashes

    print(f"Base demand: {original_demand:,.3f} TEU/week")

    master_rows: list[dict[str, Any]] = []
    route_rows: list[dict[str, Any]] = []

    # -----------------------------------------------------
    # 1. BASELINE
    # -----------------------------------------------------

    run_baseline(
        snapshot,
        master_rows,
        route_rows,
    )

    # -----------------------------------------------------
    # 2. STRUCTURAL ALTERNATIVES
    # -----------------------------------------------------

    run_optimized_scenario(
        "ALTERNATIVE_1_CONTRIBUTION_MAX",
        "STRUCTURAL_ALTERNATIVE",
        "Base demand; contribution maximization",
        "ALTERNATIVE_1",
        snapshot,
        master_rows,
        route_rows,
    )

    run_optimized_scenario(
        "ALTERNATIVE_2_FULL_DEMAND",
        "STRUCTURAL_ALTERNATIVE",
        "Base demand; 100% demand fulfillment",
        "ALTERNATIVE_2",
        snapshot,
        master_rows,
        route_rows,
        require_full_demand=True,
    )

    # -----------------------------------------------------
    # 3. DEMAND SENSITIVITY
    # -----------------------------------------------------

    for label, factor, expected_total in DEMAND_SCENARIOS:

        scenario_snapshot = create_demand_scenario(
            snapshot,
            factor,
            expected_total,
            label,
        )

        run_optimized_scenario(
            f"DEMAND_{label}",
            "DEMAND_SENSITIVITY",
            f"Demand factor {float(factor):.0%}",
            label,
            scenario_snapshot,
            master_rows,
            route_rows,
        )

    # -----------------------------------------------------
    # 4. FUEL PRICE SENSITIVITY
    # -----------------------------------------------------

    for label, change_percent in FUEL_PRICE_SCENARIOS:

        scenario_snapshot = create_fuel_price_scenario(
            snapshot,
            change_percent,
            label,
        )

        fuel_price = (
            scenario_snapshot.financial_parameters
            .fuel_price.normalized_value
        )

        run_optimized_scenario(
            label,
            "FUEL_PRICE_SENSITIVITY",
            (
                f"Fuel price change {change_percent:+.6f}%; "
                f"Rp {fuel_price:.6f} million/ton"
            ),
            label,
            scenario_snapshot,
            master_rows,
            route_rows,
        )

    # -----------------------------------------------------
    # 5. BACKHAUL SENSITIVITY
    # -----------------------------------------------------

    backhaul_snapshot, changed_records = (
        create_backhaul_scenario(snapshot)
    )

    run_optimized_scenario(
        "BACKHAUL_PLUS_50",
        "BACKHAUL_SENSITIVITY",
        (
            "+50% westbound demand; "
            f"{len(changed_records)} OD cells modified"
        ),
        "BACKHAUL_PLUS_50",
        backhaul_snapshot,
        master_rows,
        route_rows,
    )

    # -----------------------------------------------------
    # 6. TRANSIT TIME SENSITIVITY
    # -----------------------------------------------------

    for limit in TRANSIT_LIMITS:

        policy = CargoAllocationPolicy(
            maximum_one_way_transit_days=limit
        )

        alternative_result = generate_service_alternatives(
            snapshot,
            policy=policy,
        )

        run_optimized_scenario(
            f"TRANSIT_{limit:g}_DAYS",
            "TRANSIT_SENSITIVITY",
            (
                f"Maximum one-way transit "
                f"{limit:g} days; "
                f"{len(alternative_result.alternatives)} "
                f"alternatives generated"
            ),
            f"TRANSIT_{limit:g}",
            snapshot,
            master_rows,
            route_rows,
            custom_alternatives=alternative_result,
            transit_limit=limit,
        )

    # -----------------------------------------------------
    # 7. DATA INTEGRITY
    # -----------------------------------------------------

    print("\n" + "=" * 85)
    print("DATA INTEGRITY VALIDATION")
    print("=" * 85)

    reloaded_snapshot = load_processed_snapshot()

    demand_unchanged = (
        original_demand == total_demand(reloaded_snapshot)
        and original_records == reloaded_snapshot.demand_records
    )

    hashes_unchanged = (
        original_hashes == reloaded_snapshot.source_hashes
    )

    print(f"Original demand       : {original_demand:,.3f}")
    print(f"Reloaded demand       : {total_demand(reloaded_snapshot):,.3f}")
    print(f"Demand unchanged      : {demand_unchanged}")
    print(f"Source hashes unchanged: {hashes_unchanged}")

    # -----------------------------------------------------
    # 8. EXPORT
    # -----------------------------------------------------

    export_results(
        master_rows,
        route_rows,
    )

    print_final_summary(master_rows)

    print("\n" + "=" * 100)
    print("EXPERIMENT 6 COMPLETED")
    print("=" * 100)

    print(
        "Data integrity: "
        f"{'PASS' if demand_unchanged and hashes_unchanged else 'FAIL'}"
    )


if __name__ == "__main__":
    main()
