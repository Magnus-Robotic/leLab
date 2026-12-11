"""Bring the follower arm to the leader arm's pose slowly before teleoperation.

Teleoperation sends the leader's pose to the follower every loop. If the two
arms start far apart, the first command asks the follower to cover that whole
distance at once, and the snap can break a motor. This eases it over instead.
"""

from __future__ import annotations

import logging
import time
from typing import Any

SPEED_DEG_PER_S = 45.0
STEP_S = 0.02
ALREADY_ALIGNED_DEG = 5.0
MAX_EASE_S = 6.0


def ease_follower_to_leader(robot: Any, teleop: Any, logger: logging.Logger, sleep=time.sleep) -> float:
    """Move the follower to the leader's current pose; return the seconds spent."""
    target = teleop.get_action()
    present = robot.bus.sync_read("Present_Position")
    start = {f"{motor}.pos": float(value) for motor, value in present.items()}
    joints = [key for key in target if key in start]
    if not joints:
        return 0.0

    gap = max(abs(float(target[key]) - start[key]) for key in joints)
    if gap <= ALREADY_ALIGNED_DEG:
        return 0.0

    duration = min(gap / SPEED_DEG_PER_S, MAX_EASE_S)
    steps = max(1, round(duration / STEP_S))
    logger.info("Easing the follower %.0f units to the leader's pose over %.1f s", gap, duration)
    for step in range(1, steps + 1):
        fraction = step / steps
        robot.send_action(
            {key: start[key] + (float(target[key]) - start[key]) * fraction for key in joints}
        )
        sleep(STEP_S)
    return duration
