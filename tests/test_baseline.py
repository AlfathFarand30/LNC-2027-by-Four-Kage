"""Tests for KPI comparison policy and the processed baseline pipeline."""

from pathlib import Path
import unittest

from src.analysis.baseline import BASELINE_BENCHMARKS, evaluate_baseline
from src.analysis.comparison import (
    ComparisonStatus,
    KPIBenchmark,
    compare_kpis,
)
from src.calculations.kpi_calculator import KPIValue, KPICategory
from src.data.processed_loader import load_processed_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class KPIComparisonTests(unittest.TestCase):
    def test_absolute_tolerance_boundary_and_relative_deviation(self) -> None:
        benchmark = KPIBenchmark(
            "cost",
            "Cost",
            KPICategory.FINANCIAL,
            "Rp billion/year",
            10,
            0.5,
            "financial_data.xlsx, Baseline_KPI!B4",
        )
        matching = KPIValue(
            "cost",
            "Cost",
            KPICategory.FINANCIAL,
            "Rp billion/year",
            10.5,
            "test",
        )
        difference = KPIValue(
            "cost",
            "Cost",
            KPICategory.FINANCIAL,
            "Rp billion/year",
            10.51,
            "test",
        )

        match_result = compare_kpis((matching,), (benchmark,))[0]
        difference_result = compare_kpis((difference,), (benchmark,))[0]

        self.assertIs(match_result.status, ComparisonStatus.MATCH)
        self.assertEqual(match_result.absolute_deviation, 0.5)
        self.assertEqual(match_result.relative_tolerance_pct, 5)
        self.assertIs(difference_result.status, ComparisonStatus.DIFFERENCE)
        self.assertAlmostEqual(difference_result.relative_deviation_pct, 5.1)

    def test_zero_baseline_uses_absolute_tolerance_without_division(self) -> None:
        benchmark = KPIBenchmark(
            "zero_metric",
            "Zero metric",
            KPICategory.CAPACITY,
            "records",
            0,
            0.1,
            "official source cell",
        )
        actual = KPIValue(
            "zero_metric",
            "Zero metric",
            KPICategory.CAPACITY,
            "records",
            0.2,
            "test",
        )
        result = compare_kpis((actual,), (benchmark,))[0]

        self.assertIs(result.status, ComparisonStatus.DIFFERENCE)
        self.assertEqual(result.absolute_deviation, 0.2)
        self.assertIsNone(result.relative_deviation_pct)
        self.assertIsNone(result.relative_tolerance_pct)

    def test_missing_and_unbenchmarked_kpis_are_unresolved(self) -> None:
        benchmark = KPIBenchmark(
            "missing_actual",
            "Missing actual",
            KPICategory.OPERATIONAL,
            "TEU/week",
            10,
            0.5,
            "official source cell",
        )
        unbenchmarked = KPIValue(
            "no_official_value",
            "No official value",
            KPICategory.CAPACITY,
            "records",
            0,
            "CapacityReport",
        )
        results = compare_kpis((unbenchmarked,), (benchmark,))
        by_key = {result.key: result for result in results}

        self.assertIs(by_key["missing_actual"].status, ComparisonStatus.UNRESOLVED)
        self.assertIsNone(by_key["missing_actual"].actual)
        self.assertIs(
            by_key["no_official_value"].status, ComparisonStatus.UNRESOLVED
        )
        self.assertIsNone(by_key["no_official_value"].baseline)

    def test_missing_source_precision_remains_unresolved(self) -> None:
        benchmark = KPIBenchmark(
            "uncertain",
            "Uncertain KPI",
            KPICategory.ENVIRONMENTAL,
            "unit",
            5,
            None,
            "source definition is insufficient",
        )
        actual = KPIValue(
            "uncertain",
            "Uncertain KPI",
            KPICategory.ENVIRONMENTAL,
            "unit",
            5,
            "test",
        )
        result = compare_kpis((actual,), (benchmark,))[0]
        self.assertIs(result.status, ComparisonStatus.UNRESOLVED)


class ProcessedBaselineIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        snapshot = load_processed_data(PROJECT_ROOT / "data" / "processed")
        cls.evaluation = evaluate_baseline(snapshot)
        cls.kpis = {item.key: item for item in cls.evaluation.kpis}
        cls.comparisons = {
            item.key: item for item in cls.evaluation.comparisons
        }

    def test_baseline_pipeline_reuses_calculator_outputs(self) -> None:
        self.assertEqual(self.evaluation.cargo.total_demand_teu_per_week, 828)
        self.assertEqual(self.evaluation.cargo.total_allocated_teu_per_week, 714)
        self.assertEqual(self.evaluation.cargo.total_unserved_teu_per_week, 114)
        self.assertAlmostEqual(
            self.evaluation.fuel.total_annual_fuel_tons, 18069.535714285714
        )
        self.assertAlmostEqual(
            self.kpis["annual_operating_cost_billion_idr"].value,
            531.4,
            delta=0.05,
        )
        self.assertAlmostEqual(
            self.kpis["annual_co2_tons"].value, 56268.53421428571
        )

    def test_benchmark_statuses_preserve_known_and_unresolved_results(self) -> None:
        self.assertIs(
            self.comparisons["annual_revenue_billion_idr"].status,
            ComparisonStatus.MATCH,
        )
        self.assertIs(
            self.comparisons["annual_port_call_cost_billion_idr"].status,
            ComparisonStatus.MATCH,
        )
        self.assertIs(
            self.comparisons["annual_fuel_tons"].status,
            ComparisonStatus.DIFFERENCE,
        )
        self.assertIn(
            "cause remains unresolved",
            self.comparisons["annual_fuel_tons"].notes,
        )
        self.assertIs(
            self.comparisons["annual_co2_tons"].status,
            ComparisonStatus.DIFFERENCE,
        )
        self.assertIs(
            self.comparisons["co2_intensity_kg_per_teu_km"].status,
            ComparisonStatus.MATCH,
        )
        self.assertIs(
            self.comparisons["annual_transport_work_teu_km"].status,
            ComparisonStatus.UNRESOLVED,
        )
        self.assertIs(
            self.comparisons["capacity_violation_records"].status,
            ComparisonStatus.UNRESOLVED,
        )
        self.assertIs(
            self.comparisons["annual_handling_cost_billion_idr"].status,
            ComparisonStatus.UNRESOLVED,
        )

    def test_benchmarks_have_traceable_workbook_sources(self) -> None:
        benchmark_by_key = {
            benchmark.key: benchmark for benchmark in BASELINE_BENCHMARKS
        }
        self.assertEqual(
            benchmark_by_key["annual_revenue_billion_idr"].source,
            "data/raw/financial_data.xlsx, Baseline_KPI!B3",
        )
        self.assertEqual(
            benchmark_by_key["port_fulfillment.TKU"].source,
            "data/raw/financial_data.xlsx, Baseline_Port_Performance!B2",
        )
        self.assertEqual(
            benchmark_by_key["port_calls.SRD"].source,
            "data/raw/financial_data.xlsx, Baseline_Port_Performance!J3",
        )
        self.assertEqual(
            benchmark_by_key["annual_co2_kg"].value,
            1000 * benchmark_by_key["annual_co2_tons"].value,
        )
        self.assertTrue(all(item.source for item in BASELINE_BENCHMARKS))


if __name__ == "__main__":
    unittest.main()