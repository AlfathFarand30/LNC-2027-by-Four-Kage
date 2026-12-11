
import unittest

from src.data.processed_loader import load_processed_snapshot
from src.calculations.models import CargoAllocationPolicy
from src.calculations.vessel_calculator import (
    validate_route_vessel_compatibility,
)
from src.optimization.alternatives import (
    STUDY_CASE_MAX_FREQUENCY,
    generate_service_alternatives,
)


class ServiceAlternativeTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.snapshot = load_processed_snapshot()
        cls.policy = CargoAllocationPolicy()
        cls.result = generate_service_alternatives(
            cls.snapshot,
            cls.policy,
        )

    def test_alternatives_are_generated(self):
        self.assertGreater(
            len(self.result.alternatives),
            0,
        )

    def test_alternative_ids_are_unique(self):
        ids = [
            item.alternative_id
            for item in self.result.alternatives
        ]

        self.assertEqual(len(ids), len(set(ids)))

    def test_frequency_is_positive_integer(self):
        for item in self.result.alternatives:
            self.assertIsInstance(item.frequency, int)
            self.assertGreaterEqual(item.frequency, 1)

    def test_frequency_respects_study_case_limit(self):
        for item in self.result.alternatives:
            self.assertLessEqual(
                item.frequency,
                STUDY_CASE_MAX_FREQUENCY,
            )

    def test_frequency_is_only_one_or_two(self):
        permitted_frequencies = {1, 2}

        for item in self.result.alternatives:
            self.assertIn(
                item.frequency,
                permitted_frequencies,
            )

    def test_transit_time_respects_policy(self):
        for item in self.result.alternatives:
            self.assertLessEqual(
                item.one_way_transit_days,
                self.policy.maximum_one_way_transit_days,
            )

    def test_fleet_frequency_bound_is_respected(self):
        for item in self.result.alternatives:
            self.assertLessEqual(
                item.frequency,
                item.maximum_frequency,
            )

    def test_vessel_compatibility(self):
        for item in self.result.alternatives:
            validate_route_vessel_compatibility(
                item.route,
                item.vessel.vessel_type,
                self.snapshot.port_handling_times,
            )

    def test_schedule_matches_alternative(self):
        for item in self.result.alternatives:
            self.assertEqual(
                item.schedule.route_code,
                item.route.route_code,
            )
            self.assertEqual(
                item.schedule.vessel_type,
                item.vessel.vessel_type,
            )
            self.assertEqual(
                item.schedule.speed_kn,
                item.vessel.speed_kn,
            )


if __name__ == "__main__":
    unittest.main()
