"""Metric helpers for the multi-robot navigation runs.

A metric here is either per robot (arrival time, closest approach) or per scene
(success rate, collision rate). Keeping them in one module means the runner, the
tests and the report use the same definitions.

Collision is judged with the robot body, not the robot centre: the robot has a
0.25 m radius, so a run counts as a collision as soon as the clearance from the
hull to an obstacle surface reaches zero, i.e. as soon as the centre-to-surface
distance drops below 0.25 m. That is a deliberately strict reading; the looser
"centre inside the obstacle" test would hide contacts the body actually makes.
"""

from __future__ import annotations

ROBOT_RADIUS = 0.25
#: A run that comes within this much of a surface, without touching, is a near miss.
NEAR_MISS_MARGIN = 0.25


def classify_contact(clearance, radius=ROBOT_RADIUS, margin=NEAR_MISS_MARGIN):
    """Turn a centre-to-surface clearance into 'clear', 'near_miss' or 'collision'."""
    if clearance < radius:
        return "collision"
    if clearance < radius + margin:
        return "near_miss"
    return "clear"


def penetrates(clearance):
    """True when the hull overlaps the obstacle, not merely touches it."""
    return clearance < 0.0


def summarise(statuses, arrivals, min_clearances,
              radius=ROBOT_RADIUS, margin=NEAR_MISS_MARGIN):
    """Aggregate one scene over every robot run.

    Parameters
    ----------
    statuses : list of str
        One of ``'success'``, ``'collision'``, ``'timeout'`` per robot run.
    arrivals : list of float or None
        Arrival time of each robot run, ``None`` if it never reached the goal.
    min_clearances : list of float
        Closest approach to any obstacle surface during the run.
    """
    if not (len(statuses) == len(arrivals) == len(min_clearances)):
        raise ValueError("statuses, arrivals and min_clearances must have the same length")
    if not statuses:
        raise ValueError("an empty run has no metrics")

    n = len(statuses)
    reached = [a for a in arrivals if a is not None]
    classes = [classify_contact(c, radius, margin) for c in min_clearances]

    return {
        "robot_runs": n,
        "success": statuses.count("success"),
        "collision": statuses.count("collision"),
        "timeout": statuses.count("timeout"),
        "success_rate": round(100.0 * statuses.count("success") / n, 1),
        "collision_rate": round(100.0 * statuses.count("collision") / n, 1),
        "timeout_rate": round(100.0 * statuses.count("timeout") / n, 1),
        "near_miss": sum(1 for c in classes if c == "near_miss"),
        "penetration": sum(1 for c in min_clearances if penetrates(c)),
        "mean_arrival": round(float(sum(reached) / len(reached)), 2) if reached else None,
        "mean_min_clearance": round(float(sum(min_clearances) / n), 3),
        "worst_min_clearance": round(float(min(min_clearances)), 3),
    }
