"""Baseline calculation pipeline and official, source-traceable KPI values."""

from __future__ import annotations

from dataclasses import dataclass

from src.analysis.comparison import (
    KPIBenchmark,
    KPIComparison,
    compare_kpis,
)
from src.calculations.capacity import calculate_capacity_report
from src.calculations.cargo_calculator import allocate_snapshot_cargo
from src.calculations.cost_calculator import (
    FinancialCostBreakdown,
    calculate_financial_costs,
)
from src.calculations.emissions_calculator import (
    calculate_environmental_performance,
)
from src.calculations.fuel_calculator import calculate_fuel_consumption
from src.calculations.kpi_calculator import (
    KPIValue,
    KPICategory,
    calculate_kpis,
)
from src.calculations.models import (
    AllocationNetworkScope,
    CalculationInputSnapshot,
    CapacityReport,
    CargoAllocationReport,
    EnvironmentalPerformance,
    FleetPlan,
    FuelConsumptionReport,
    RouteAnalysis,
    ScheduleResult,
)
from src.calculations.route_calculator import calculate_baseline_routes
from src.calculations.schedule import calculate_snapshot_schedule
from src.calculations.vessel_calculator import (
    calculate_fleet_plan,
    requirement_from_schedule,
)


_PORT_BENCHMARK_ROWS = (
    ("TKU", "B", 89, 1),
    ("TSM", "C", 89, 3),
    ("BNR", "D", 91, 2),
    ("PGD", "E", 84, 2),
    ("LSJ", "F", 97, 2),
    ("TRB", "G", 0, 0),
    ("KRT", "H", 100, 4),
    ("TMT", "I", 100, 4),
    ("SRD", "J", 100, 2),
)


BASELINE_BENCHMARKS: tuple[KPIBenchmark, ...] = (
    KPIBenchmark(
        "annual_revenue_billion_idr",
        "Annual revenue",
        KPICategory.FINANCIAL,
        "Rp billion/year",
        421.5,
        0.05,
        "data/raw/financial_data.xlsx, Baseline_KPI!B3",
    ),
    KPIBenchmark(
        "annual_operating_cost_billion_idr",
        "Annual operating cost",
        KPICategory.FINANCIAL,
        "Rp billion/year",
        531.4,
        0.05,
        "data/raw/financial_data.xlsx, Baseline_KPI!B4",
    ),
    KPIBenchmark(
        "annual_fleet_cost_billion_idr",
        "Annual fleet cost",
        KPICategory.FINANCIAL,
        "Rp billion/year",
        236.7,
        0.05,
        "data/raw/financial_data.xlsx, Baseline_KPI!B5",
    ),
    KPIBenchmark(
        "annual_fuel_cost_billion_idr",
        "Annual fuel cost",
        KPICategory.FINANCIAL,
        "Rp billion/year",
        198.7,
        0.05,
        "data/raw/financial_data.xlsx, Baseline_KPI!B6",
        "Fuel-cost deviation inherits the unresolved fuel-consumption discrepancy.",
    ),
    KPIBenchmark(
        "annual_port_call_cost_billion_idr",
        "Annual port-call cost",
        KPICategory.FINANCIAL,
        "Rp billion/year",
        11.2,
        0.05,
        "data/raw/financial_data.xlsx, Baseline_KPI!B7",
    ),
    KPIBenchmark(
        "annual_handling_transshipment_billion_idr",
        "Annual handling and transshipment",
        KPICategory.FINANCIAL,
        "Rp billion/year",
        84.7,
        0.05,
        "data/raw/financial_data.xlsx, Baseline_KPI!B8",
        "The workbook reports a combined value, not separate handling and surcharge benchmarks.",
    ),
    KPIBenchmark(
        "annual_contribution_billion_idr",
        "Annual contribution",
        KPICategory.FINANCIAL,
        "Rp billion/year",
        -109.9,
        0.05,
        "data/raw/financial_data.xlsx, Baseline_KPI!B9",
    ),
    KPIBenchmark(
        "cost_per_teu_million_idr",
        "Cost per transported TEU",
        KPICategory.FINANCIAL,
        "Rp million/TEU",
        14.31,
        0.005,
        "data/raw/financial_data.xlsx, Baseline_KPI!B10",
    ),
    KPIBenchmark(
        "demand_total_teu_per_week",
        "Total demand",
        KPICategory.OPERATIONAL,
        "TEU/week",
        828,
        0.5,
        "data/raw/financial_data.xlsx, Baseline_KPI!B11 ('714 dari 828')",
    ),
    KPIBenchmark(
        "transported_cargo_teu_per_week",
        "Transported cargo",
        KPICategory.OPERATIONAL,
        "TEU/week",
        714,
        0.5,
        "data/raw/financial_data.xlsx, Baseline_KPI!B11 ('714 dari 828')",
    ),
    KPIBenchmark(
        "unserved_demand_teu_per_week",
        "Unserved demand",
        KPICategory.OPERATIONAL,
        "TEU/week",
        114,
        0.5,
        "Derived from data/raw/financial_data.xlsx, Baseline_KPI!B11 (828 - 714)",
    ),
    KPIBenchmark(
        "demand_fulfillment_pct",
        "Demand fulfillment",
        KPICategory.OPERATIONAL,
        "%",
        86.2,
        0.05,
        "data/raw/financial_data.xlsx, KPI_Targets!D6",
    ),
    KPIBenchmark(
        "slot_utilization_total_pct",
        "Total slot utilization",
        KPICategory.OPERATIONAL,
        "%",
        24.8,
        0.05,
        "data/raw/financial_data.xlsx, Baseline_KPI!B12",
    ),
    KPIBenchmark(
        "slot_utilization_outbound_pct",
        "Outbound slot utilization",
        KPICategory.OPERATIONAL,
        "%",
        38.4,
        0.05,
        "data/raw/financial_data.xlsx, Baseline_KPI!B13",
    ),
    KPIBenchmark(
        "slot_utilization_return_pct",
        "Return slot utilization",
        KPICategory.OPERATIONAL,
        "%",
        11.2,
        0.05,
        "data/raw/financial_data.xlsx, Baseline_KPI!B14",
    ),
    KPIBenchmark(
        "annual_fuel_tons",
        "Annual fuel consumption",
        KPICategory.ENVIRONMENTAL,
        "tons/year",
        18068,
        0.5,
        "data/raw/financial_data.xlsx, Baseline_KPI!B15",
        "The deviation is measurable; its underlying cause remains unresolved.",
    ),
    KPIBenchmark(
        "annual_co2_tons",
        "Annual CO2 emissions",
        KPICategory.ENVIRONMENTAL,
        "tons/year",
        56264,
        0.5,
        "data/raw/financial_data.xlsx, Baseline_KPI!B16",
        "This derived KPI carries the unresolved annual-fuel discrepancy.",
    ),
    KPIBenchmark(
        "annual_co2_kg",
        "Annual CO2 emissions",
        KPICategory.ENVIRONMENTAL,
        "kg/year",
        56264000,
        500,
        "Derived from data/raw/financial_data.xlsx, Baseline_KPI!B16 (tons × 1,000)",
    ),
    KPIBenchmark(
        "co2_intensity_kg_per_teu_km",
        "CO2 intensity",
        KPICategory.ENVIRONMENTAL,
        "kg CO2/TEU-km",
        0.711,
        0.0005,
        "data/raw/financial_data.xlsx, Baseline_KPI!B17",
    ),
) + tuple(
    benchmark
    for code, column, fulfillment, calls in _PORT_BENCHMARK_ROWS
    for benchmark in (
        KPIBenchmark(
            f"port_fulfillment.{code}",
            f"{code} demand fulfillment",
            KPICategory.OPERATIONAL,
            "%",
            fulfillment,
            0.5,
            f"data/raw/financial_data.xlsx, Baseline_Port_Performance!{column}2",
        ),
        KPIBenchmark(
            f"port_calls.{code}",
            f"{code} calls per week",
            KPICategory.OPERATIONAL,
            "calls/week",
            calls,
            0.5,
            f"data/raw/financial_data.xlsx, Baseline_Port_Performance!{column}3",
        ),
    )
)


@dataclass(frozen=True)
class BaselineEvaluation:
    routes: tuple[RouteAnalysis, ...]
    schedules: tuple[ScheduleResult, ...]
    cargo: CargoAllocationReport
    capacity: CapacityReport
    fleet_plan: FleetPlan
    fuel: FuelConsumptionReport
    environmental: EnvironmentalPerformance
    financial: FinancialCostBreakdown
    kpis: tuple[KPIValue, ...]
    comparisons: tuple[KPIComparison, ...]


def evaluate_baseline(
    snapshot: CalculationInputSnapshot,
) -> BaselineEvaluation:
    """Run the validated baseline pipeline and compare its KPIs to workbook values."""
    routes = calculate_baseline_routes(snapshot)
    configurations = {
        route.route_code: route for route in snapshot.baseline_routes
    }
    if len(configurations) != len(snapshot.baseline_routes):
        raise ValueError("Baseline configuration contains duplicate route codes.")
    schedules = tuple(
        calculate_snapshot_schedule(
            route,
            snapshot,
            configurations[route.route_code].vessel_type,
            configurations[route.route_code].speed_kn,
            configurations[route.route_code].frequency_round_trips_per_week,
        )
        for route in routes
    )
    cargo = allocate_snapshot_cargo(
        snapshot,
        routes,
        schedules,
        network_scope=AllocationNetworkScope.BASELINE,
    )
    capacity = calculate_capacity_report(cargo)
    fleet_plan = calculate_fleet_plan(
        snapshot,
        routes,
        tuple(requirement_from_schedule(schedule) for schedule in schedules),
    )
    fuel = calculate_fuel_consumption(snapshot, schedules)
    environmental = calculate_environmental_performance(snapshot, fuel, cargo)
    financial = calculate_financial_costs(
        cargo_allocation=cargo,
        fleet_plan=fleet_plan,
        fuel_report=fuel,
        tariff_records=snapshot.tariff_records,
        fleet_costs=snapshot.fleet_costs,
        route_analyses=routes,
        schedules=schedules,
        ports=snapshot.ports,
        fuel_price_million_idr_per_ton=float(
            snapshot.financial_parameters.fuel_price.normalized_value
        ),
        layup_factor=(
            snapshot.financial_parameters.owned_vessel_layup_rate.normalized_value
            / 100
        ),
        weeks_per_year=snapshot.operational_configuration.operating_weeks_per_year,
        days_per_year=snapshot.operational_configuration.operating_days_per_year,
    )
    kpis = calculate_kpis(
        cargo=cargo,
        capacity=capacity,
        route_analyses=routes,
        schedules=schedules,
        financial=financial,
        environmental=environmental,
        ports=snapshot.ports,
    )
    comparisons = compare_kpis(kpis, BASELINE_BENCHMARKS)
    return BaselineEvaluation(
        routes=routes,
        schedules=schedules,
        cargo=cargo,
        capacity=capacity,
        fleet_plan=fleet_plan,
        fuel=fuel,
        environmental=environmental,
        financial=financial,
        kpis=kpis,
        comparisons=comparisons,
    )