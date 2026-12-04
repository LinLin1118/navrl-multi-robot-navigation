"""Sanity checks on the shipped results file.

These do not re-run the policy (that needs torch); they verify that the numbers in
results/results.json agree with the metric definitions and with results/episodes.csv,
so the report, the tables and the code cannot drift apart.
"""

import csv
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

import metrics  # noqa: E402

RESULTS = os.path.join(ROOT, "results", "results.json")
EPISODES = os.path.join(ROOT, "results", "episodes.csv")


@unittest.skipUnless(os.path.exists(RESULTS), "results.json not present")
class TestShippedResults(unittest.TestCase):
    def setUp(self):
        with open(RESULTS, encoding="utf-8") as fh:
            self.scenes = json.load(fh)

    def test_three_scenes(self):
        labels = [s["scenario"] for s in self.scenes]
        self.assertEqual(len(labels), 3)
        self.assertIn("Static (15)", labels)
        self.assertIn("Dynamic (15)", labels)
        self.assertIn("Mixed (15)", labels)

    def test_robot_count_and_obstacle_split(self):
        for s in self.scenes:
            self.assertEqual(s["robots"], 6)
            self.assertEqual(s["static"] + s["dynamic"], 15)
            self.assertEqual(s["robot_runs"], s["episodes"] * s["robots"])

    def test_rates_are_exclusive_and_complete(self):
        for s in self.scenes:
            self.assertEqual(s["success"] + s["collision"] + s["timeout"], s["robot_runs"])
            total = s["success_rate"] + s["collision_rate"] + s["timeout_rate"]
            self.assertAlmostEqual(total, 100.0, places=1, msg=s["scenario"])
            self.assertAlmostEqual(s["success_rate"],
                                   100.0 * s["success"] / s["robot_runs"], places=1)

    def test_reward_terms_add_up(self):
        for s in self.scenes:
            terms = s["reward_terms"]
            total = (terms["goal_progress"] + terms["alive_bonus"]
                     + terms["static_safety"] + terms["dynamic_safety"]
                     + terms["smoothness"] + terms["height"])
            self.assertAlmostEqual(total, s["mean_reward_per_robot"],
                                   delta=max(1.0, abs(total) * 0.005), msg=s["scenario"])

    def test_clearances_are_consistent(self):
        for s in self.scenes:
            self.assertLessEqual(s["worst_min_clearance"], s["mean_min_clearance"])


@unittest.skipUnless(os.path.exists(EPISODES), "episodes.csv not present")
class TestShippedEpisodes(unittest.TestCase):
    def setUp(self):
        with open(EPISODES, newline="", encoding="utf-8") as fh:
            self.rows = list(csv.DictReader(fh))
        with open(RESULTS, encoding="utf-8") as fh:
            self.scenes = {s["scenario"]: s for s in json.load(fh)}

    def test_row_count(self):
        expected = sum(s["robot_runs"] for s in self.scenes.values())
        self.assertEqual(len(self.rows), expected)

    def test_statuses_match_the_summary(self):
        for name, scene in self.scenes.items():
            rows = [r for r in self.rows if r["scenario"] == name]
            self.assertEqual(len(rows), scene["robot_runs"])
            for status, key in (("success", "success"),
                                ("collision", "collision"),
                                ("timeout", "timeout")):
                self.assertEqual(sum(1 for r in rows if r["status"] == status),
                                 scene[key], "%s/%s" % (name, status))

    def test_min_clearance_matches_classification(self):
        # One direction only. A collision always ends with body contact, but a close
        # approach does not always end a run: once a robot reaches its goal it stops and
        # is no longer counted as an obstacle, so a later pass within 0.5 m of it is not
        # a contact. The recorded minimums are taken while the robot was still running.
        for r in self.rows:
            if r["status"] != "collision":
                continue
            c = float(r["min_clearance"])
            peer = r.get("min_peer_distance") or ""
            peer = float(peer) if peer else float("inf")
            self.assertTrue(c < metrics.ROBOT_RADIUS or peer < 2 * metrics.ROBOT_RADIUS,
                            "%s seed %s robot %s" % (r["scenario"], r["seed"], r["robot"]))


if __name__ == "__main__":
    unittest.main()
