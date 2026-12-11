
"""Tests for the maritime optimization MILP model."""

import unittest
from collections import defaultdict

import numpy as np

from src.data.processed_loader import load_processed_snapshot
from src.optimization.model_builder import build_optimization_model


class TestOptimizationModel(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.snapshot = load_processed_snapshot()
        cls.model = build_optimization_model(cls.snapshot)

        cls.constraint_index = {
            name: index
            for index, name in enumerate(
                cls.model.constraint_names
            )
        }

    def get_constraint_row(self, name):
        self.assertIn(
            name,
            self.constraint_index,
            f"Missing constraint: {name}",
        )

        row_index = self.constraint_index[name]

        return self.model.constraint_matrix.getrow(
            row_index
        ).toarray().ravel()

    def test_model_dimensions(self):
        self.assertEqual(
            self.model.constraint_matrix.shape,
            (
                len(self.model.constraint_names),
                len(self.model.objective),
            ),
        )

        self.assertEqual(
            len(self.model.integrality),
            len(self.model.objective),
        )

    def test_all_existing_constraint_families_remain(self):
        prefixes = {
            name.split("[")[0]
            for name in self.model.constraint_names
        }

        expected = {
            "one_alternative_per_route",
            "minimum_port_calls",
            "od_demand",
            "minimum_port_demand_fulfillment",
            "service_leg_capacity",
            "transshipment_capacity",
            "fleet_requirement_balance",
            "owned_fleet_balance",
            "charter_availability",
        }

        self.assertTrue(
            expected.issubset(prefixes),
            f"Missing constraint families: {expected - prefixes}",
        )

    def test_minimum_port_calls_constraints_exist(self):
        for port in self.snapshot.ports:
            name = f"minimum_port_calls[{port.port_code}]"

            self.assertIn(
                name,
                self.constraint_index,
            )

    def test_minimum_port_calls_lower_bounds(self):
        lower_bounds = self.model.constraints.lb

        for port in self.snapshot.ports:
            name = f"minimum_port_calls[{port.port_code}]"
            row_index = self.constraint_index[name]

            self.assertAlmostEqual(
                lower_bounds[row_index],
                float(port.minimum_calls_per_week),
            )

    def test_minimum_port_calls_coefficients(self):
        for port in self.snapshot.ports:
            name = f"minimum_port_calls[{port.port_code}]"

            actual = self.get_constraint_row(name)

            expected = np.zeros(
                len(self.model.objective)
            )

            for alternative in self.model.alternatives.alternatives:
                visits = {
                    visit.port_code: visit.visits_per_round_trip
                    for visit in alternative.route.port_visits
                }

                if port.port_code in visits:
                    variable_index = (
                        self.model.alternative_variables[
                            alternative.alternative_id
                        ]
                    )

                    expected[variable_index] += (
                        float(alternative.frequency)
                        * float(visits[port.port_code])
                    )

            np.testing.assert_allclose(
                actual,
                expected,
                rtol=1e-9,
                atol=1e-9,
                err_msg=f"Incorrect port-call coefficients for {port.port_code}",
            )

    def test_port_fulfillment_constraints_exist(self):
        for port in self.snapshot.ports:
            name = (
                "minimum_port_demand_fulfillment"
                f"[{port.port_code}]"
            )

            self.assertIn(
                name,
                self.constraint_index,
            )

    def test_port_fulfillment_lower_bounds(self):
        demand_by_port = defaultdict(float)

        for demand in self.snapshot.demand_records:
            value = float(demand.demand_teu_per_week)

            demand_by_port[demand.origin] += value
            demand_by_port[demand.destination] += value

        lower_bounds = self.model.constraints.lb

        for port in self.snapshot.ports:
            name = (
                "minimum_port_demand_fulfillment"
                f"[{port.port_code}]"
            )

            row_index = self.constraint_index[name]

            target = 0.95 if port.is_3tp else 0.90

            expected = (
                target * demand_by_port[port.port_code]
            )

            self.assertAlmostEqual(
                lower_bounds[row_index],
                expected,
                places=8,
            )

    def test_port_fulfillment_coefficients(self):
        for port in self.snapshot.ports:
            name = (
                "minimum_port_demand_fulfillment"
                f"[{port.port_code}]"
            )

            actual = self.get_constraint_row(name)

            expected = np.zeros(
                len(self.model.objective)
            )

            for path in self.model.cargo_paths.paths:
                if (
                    path.origin == port.port_code
                    or path.destination == port.port_code
                ):
                    variable_index = (
                        self.model.cargo_variables[path.path_id]
                    )

                    expected[variable_index] += 1.0

            np.testing.assert_allclose(
                actual,
                expected,
                rtol=1e-9,
                atol=1e-9,
                err_msg=(
                    "Incorrect demand fulfillment coefficients "
                    f"for {port.port_code}"
                ),
            )

    def test_transshipment_is_not_double_counted_as_local_demand(self):
        transfer_only_paths = [
            path
            for path in self.model.cargo_paths.paths
            for port_code in path.transshipment_ports
            if (
                port_code != path.origin
                and port_code != path.destination
            )
        ]

        self.assertTrue(
            transfer_only_paths,
            "No transfer-only paths were found for this test.",
        )

        for path in transfer_only_paths:
            for port_code in path.transshipment_ports:
                if port_code in (
                    path.origin,
                    path.destination,
                ):
                    continue

                name = (
                    "minimum_port_demand_fulfillment"
                    f"[{port_code}]"
                )

                row = self.get_constraint_row(name)

                variable_index = (
                    self.model.cargo_variables[path.path_id]
                )

                self.assertAlmostEqual(
                    row[variable_index],
                    0.0,
                    msg=(
                        f"Transshipment cargo on {path.path_id} "
                        f"was incorrectly counted as local demand "
                        f"at {port_code}."
                    ),
                )


if __name__ == "__main__":
    unittest.main()
