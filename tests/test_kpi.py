
"""Tests for aggregation of existing calculation reports into KPIs."""

from types import SimpleNamespace
import unittest

from src.calculations.cost_calculator import FinancialCostBreakdown
from src.calculations.kpi_calculator import calculate_kpis


class KPICalculationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cargo = SimpleNamespace(
            total_demand_teu_per_week=100,
            total_allocated_teu_per_week=75,
            total_unserved_teu_per_week=25,
            od_allocations=(
                SimpleNamespace(
                    origin="A",
                    destination="B",
                    original_demand_teu_per_week=80,
                    allocated_demand_teu_per_week=60,
                ),
                SimpleNamespace(
                    origin="B",
                    destination="C",
                    original_demand_teu_per_week=20,
                    allocated_demand_teu_per_week=15,
                ),
            ),
        )

        self.capacity = SimpleNamespace(
            network_slot_utilization=1220 / 4600,
            service_leg_loads=(
                SimpleNamespace(
                    route_code="R1",
                    sequence_number=1,
                    load_teu_per_week=5,
                    nominal_capacity_teu_per_week=10,
                ),
                SimpleNamespace(
                    route_code="R1",
                    sequence_number=2,
                    load_teu_per_week=15,
                    nominal_capacity_teu_per_week=30,
                ),
                SimpleNamespace(
                    route_code="R1",
                    sequence_number=3,
                    load_teu_per_week=12,
                    nominal_capacity_teu_per_week=60,
                ),
            ),
            violations=(
                SimpleNamespace(resource_type="service_leg"),
                SimpleNamespace(resource_type="transfer_yard"),
            ),
        )

        self.routes = (
            SimpleNamespace(
                route_code="R1",
                outbound_legs=(
                    SimpleNamespace(
                        route_code="R1",
                        sequence_number=1,
                        distance_nm=10,
                    ),
                    SimpleNamespace(
                        route_code="R1",
                        sequence_number=2,
                        distance_nm=30,
                    ),
                ),
                return_legs=(
                    SimpleNamespace(
                        route_code="R1",
                        sequence_number=3,
                        distance_nm=60,
                    ),
                ),
                port_visits=(
                    SimpleNamespace(
                        port_code="A",
                        visits_per_round_trip=1,
                    ),
                    SimpleNamespace(
                        port_code="B",
                        visits_per_round_trip=2,
                    ),
                ),
            ),
        )

        self.schedules = (
            SimpleNamespace(
                route_code="R1",
                frequency_round_trips_per_week=2,
            ),
        )

        self.financial = FinancialCostBreakdown(
            annual_revenue_million_idr=1000,
            annual_fleet_cost_million_idr=2000,
            annual_fuel_cost_million_idr=3000,
            annual_port_call_cost_million_idr=4000,
            annual_handling_cost_million_idr=100,
            annual_transshipment_surcharge_million_idr=50,
            annual_total_handling_transshipment_million_idr=150,
            annual_total_operating_cost_million_idr=10000,
            annual_contribution_million_idr=-9000,
            annual_transported_teu=3900,
            cost_per_teu_million_idr=10000 / 3900,
            port_call_cost_basis="test",
        )

        self.environmental = SimpleNamespace(
            annual_fuel_tons=20,
            annual_co2_tons=62.28,
            annual_co2_kg=62280,
            annual_transport_work_teu_km=100000,
            co2_intensity_kg_per_teu_km=0.6228,
            annual_network_transport_work_teu_km=120000,
            network_co2_intensity_kg_per_teu_km=0.519,
        )

        self.ports = tuple(
            SimpleNamespace(port_code=code)
            for code in ("A", "B", "C")
        )

        self.values = calculate_kpis(
            cargo=self.cargo,
            capacity=self.capacity,
            route_analyses=self.routes,
            schedules=self.schedules,
            financial=self.financial,
            environmental=self.environmental,
            ports=self.ports,
        )

        self.by_key = {
            value.key: value
            for value in self.values
        }

    def test_operational_totals_and_directional_utilization(self) -> None:
        self.assertEqual(
            self.by_key["demand_total_teu_per_week"].value,
            100,
        )
        self.assertEqual(
            self.by_key["transported_cargo_teu_per_week"].value,
            75,
        )
        self.assertEqual(
            self.by_key["unserved_demand_teu_per_week"].value,
            25,
        )
        self.assertEqual(
            self.by_key["demand_fulfillment_pct"].value,
            75,
        )

        self.assertAlmostEqual(
            self.by_key["slot_utilization_total_pct"].value,
            1220 / 4600 * 100,
        )
        self.assertAlmostEqual(
            self.by_key["slot_utilization_outbound_pct"].value,
            50.0,
        )
        self.assertAlmostEqual(
            self.by_key["slot_utilization_return_pct"].value,
            20.0,
        )

    def test_total_utilization_is_distance_weighted_not_average(self) -> None:
        outbound = self.by_key[
            "slot_utilization_outbound_pct"
        ].value

        returning = self.by_key[
            "slot_utilization_return_pct"
        ].value

        total = self.by_key[
            "slot_utilization_total_pct"
        ].value

        self.assertAlmostEqual(outbound, 50.0)
        self.assertAlmostEqual(returning, 20.0)
        self.assertAlmostEqual(total, 1220 / 4600 * 100)

        self.assertNotAlmostEqual(
            total,
            (outbound + returning) / 2,
        )

    def test_port_fulfillment_and_calls_use_reported_flows_and_frequency(
        self,
    ) -> None:
        self.assertEqual(
            self.by_key["port_fulfillment.A"].value,
            75,
        )
        self.assertEqual(
            self.by_key["port_fulfillment.B"].value,
            75,
        )
        self.assertEqual(
            self.by_key["port_fulfillment.C"].value,
            75,
        )

        self.assertEqual(
            self.by_key["port_calls.A"].value,
            2,
        )
        self.assertEqual(
            self.by_key["port_calls.B"].value,
            4,
        )
        self.assertEqual(
            self.by_key["port_calls.C"].value,
            0,
        )

    def test_financial_unit_conversion_environmental_and_capacity_kpis(
        self,
    ) -> None:
        self.assertEqual(
            self.by_key["annual_revenue_billion_idr"].value,
            1,
        )
        self.assertEqual(
            self.by_key["annual_operating_cost_billion_idr"].value,
            10,
        )

        self.assertAlmostEqual(
            self.by_key["cost_per_teu_million_idr"].value,
            10000 / 3900,
        )

        self.assertEqual(
            self.by_key["annual_fuel_tons"].value,
            20,
        )
        self.assertEqual(
            self.by_key["annual_co2_kg"].value,
            62280,
        )
        self.assertEqual(
            self.by_key["annual_transport_work_teu_km"].value,
            100000,
        )
        self.assertEqual(
            self.by_key["annual_network_transport_work_teu_km"].value,
            120000,
        )
        self.assertEqual(
            self.by_key["network_co2_intensity_kg_per_teu_km"].value,
            0.519,
        )
        self.assertEqual(
            self.by_key["capacity_violation_records"].value,
            2,
        )
        self.assertEqual(
            self.by_key["yard_capacity_violation_records"].value,
            1,
        )

    def test_zero_demand_marks_fulfillment_not_applicable(self) -> None:
        zero_cargo = SimpleNamespace(
            total_demand_teu_per_week=0,
            total_allocated_teu_per_week=0,
            total_unserved_teu_per_week=0,
            od_allocations=(),
        )

        values = calculate_kpis(
            cargo=zero_cargo,
            capacity=self.capacity,
            route_analyses=self.routes,
            schedules=self.schedules,
            financial=self.financial,
            environmental=self.environmental,
            ports=self.ports,
        )

        by_key = {
            value.key: value
            for value in values
        }

        self.assertIsNone(
            by_key["demand_fulfillment_pct"].value
        )
        self.assertIsNone(
            by_key["port_fulfillment.A"].value
        )

    def test_missing_capacity_service_leg_raises_error(self) -> None:
        incomplete_capacity = SimpleNamespace(
            **{
                **vars(self.capacity),
                "service_leg_loads": (
                    self.capacity.service_leg_loads[:2]
                ),
            }
        )

        with self.assertRaisesRegex(
            ValueError,
            "mappings do not match",
        ):
            calculate_kpis(
                cargo=self.cargo,
                capacity=incomplete_capacity,
                route_analyses=self.routes,
                schedules=self.schedules,
                financial=self.financial,
                environmental=self.environmental,
                ports=self.ports,
            )

    def test_unmatched_capacity_service_leg_raises_error(self) -> None:
        unmatched_row = SimpleNamespace(
            route_code="R2",
            sequence_number=1,
            load_teu_per_week=5,
            nominal_capacity_teu_per_week=10,
        )

        invalid_capacity = SimpleNamespace(
            **{
                **vars(self.capacity),
                "service_leg_loads": (
                    *self.capacity.service_leg_loads,
                    unmatched_row,
                ),
            }
        )

        with self.assertRaisesRegex(
            ValueError,
            "mappings do not match",
        ):
            calculate_kpis(
                cargo=self.cargo,
                capacity=invalid_capacity,
                route_analyses=self.routes,
                schedules=self.schedules,
                financial=self.financial,
                environmental=self.environmental,
                ports=self.ports,
            )

    def test_duplicate_capacity_service_leg_raises_error(self) -> None:
        duplicated_capacity = SimpleNamespace(
            **{
                **vars(self.capacity),
                "service_leg_loads": (
                    *self.capacity.service_leg_loads,
                    self.capacity.service_leg_loads[0],
                ),
            }
        )

        with self.assertRaisesRegex(
            ValueError,
            "Duplicate capacity service-leg identity",
        ):
            calculate_kpis(
                cargo=self.cargo,
                capacity=duplicated_capacity,
                route_analyses=self.routes,
                schedules=self.schedules,
                financial=self.financial,
                environmental=self.environmental,
                ports=self.ports,
            )


if __name__ == "__main__":
    unittest.main()
