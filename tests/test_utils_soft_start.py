"""The follower eases to the leader's pose instead of snapping to it."""

from __future__ import annotations

import logging

from lelab.utils.soft_start import SPEED_DEG_PER_S, ease_follower_to_leader


class _Bus:
    def __init__(self, positions):
        self.positions = positions

    def sync_read(self, register):
        assert register == "Present_Position"
        return dict(self.positions)


class _Follower:
    def __init__(self, positions):
        self.bus = _Bus(positions)
        self.sent = []

    def send_action(self, action):
        self.sent.append(action)
        return action


class _Leader:
    def __init__(self, action):
        self.action = action

    def get_action(self):
        return dict(self.action)


LOG = logging.getLogger("test")


def test_far_apart_arms_move_in_small_steps_and_end_on_the_leader():
    follower = _Follower({"shoulder_pan": 90.0, "gripper": 0.0})
    leader = _Leader({"shoulder_pan.pos": -90.0, "gripper.pos": 50.0})

    spent = ease_follower_to_leader(follower, leader, LOG, sleep=lambda _s: None)

    assert spent == 180.0 / SPEED_DEG_PER_S
    assert len(follower.sent) > 100
    first = follower.sent[0]["shoulder_pan.pos"]
    assert 90.0 - first < 5.0
    assert follower.sent[-1] == {"shoulder_pan.pos": -90.0, "gripper.pos": 50.0}
    steps = [b["shoulder_pan.pos"] - a["shoulder_pan.pos"] for a, b in zip(follower.sent, follower.sent[1:], strict=False)]
    assert max(abs(s) for s in steps) < 5.0


def test_aligned_arms_start_straight_away():
    follower = _Follower({"shoulder_pan": 10.0})
    leader = _Leader({"shoulder_pan.pos": 12.0})

    assert ease_follower_to_leader(follower, leader, LOG, sleep=lambda _s: None) == 0.0
    assert follower.sent == []
