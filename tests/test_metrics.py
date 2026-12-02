"""Tests for the metric definitions."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import metrics  # noqa: E402


class TestContactClassification(unittest.TestCase):
    def test_far_away_is_clear(self):
        self.assertEqual(metrics.classify_contact(0.7), "clear")

    def test_just_outside_the_body_is_a_near_miss(self):
        self.assertEqual(metrics.classify_contact(0.3), "near_miss")

    def test_touching_the_body_is_a_collision(self):
        self.assertEqual(metrics.classify_contact(0.2), "collision")

    def test_exactly_at_the_radius_is_a_near_miss(self):
        # the threshold is exclusive: touching the margin is not yet a contact
        self.assertEqual(metrics.classify_contact(0.25), "near_miss")

    def test_exactly_at_the_margin_is_clear(self):
        self.assertEqual(metrics.classify_contact(0.5), "clear")

    def test_overlap_is_detected_separately(self):
        self.assertTrue(metrics.penetrates(-0.01))
        self.assertFalse(metrics.penetrates(0.0))


class TestSummarise(unittest.TestCase):
    def test_all_arrive(self):
        out = metrics.summarise(["success"] * 3, [1.0, 2.0, 3.0], [0.6, 0.6, 0.6])
        self.assertEqual(out["success"], 3)
        self.assertEqual(out["success_rate"], 100.0)
        self.assertAlmostEqual(out["mean_arrival"], 2.0)

    def test_rates_are_over_every_robot_run(self):
        out = metrics.summarise(
            ["success", "collision", "timeout", "success"],
            [1.0, None, None, 3.0],
            [0.6, 0.1, 0.7, 0.6],
        )
        self.assertEqual(out["success"], 2)
        self.assertEqual(out["collision"], 1)
        self.assertEqual(out["timeout"], 1)
        self.assertEqual(out["success_rate"], 50.0)
        self.assertEqual(out["collision_rate"], 25.0)
        self.assertAlmostEqual(out["mean_arrival"], 2.0)

    def test_near_miss_and_penetration_are_counted(self):
        out = metrics.summarise(
            ["success", "success", "success", "collision"],
            [1, 1, 1, None], [0.6, 0.3, -0.2, 0.1],
        )
        # 0.3 is inside the near-miss band; -0.2 and 0.1 are body contact
        self.assertEqual(out["near_miss"], 1)
        self.assertEqual(out["penetration"], 1)
        self.assertAlmostEqual(out["worst_min_clearance"], -0.2)

    def test_length_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            metrics.summarise(["success"], [1.0], [0.1, 0.2])

    def test_empty_run_is_rejected(self):
        with self.assertRaises(ValueError):
            metrics.summarise([], [], [])


if __name__ == "__main__":
    unittest.main()
