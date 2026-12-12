import { describe, expect, it } from "vitest";
import { isMotorRangeComplete, jointName, motorRangeProgress } from "./calibrationTargets";

const REAL_LEADER = {
  shoulder_pan: 2539,
  shoulder_lift: 2364,
  elbow_flex: 2184,
  wrist_flex: 2143,
  gripper: 639,
};

const REAL_FOLLOWER = {
  shoulder_pan: 2455,
  shoulder_lift: 2380,
  elbow_flex: 2194,
  wrist_flex: 2243,
  gripper: 1650,
};

describe("calibration targets", () => {
  it("turns every joint of a real, fully moved leader arm green", () => {
    for (const [motor, range] of Object.entries(REAL_LEADER)) {
      expect(isMotorRangeComplete("teleop", motor, range), motor).toBe(true);
    }
  });

  it("turns every joint of a real, fully moved follower arm green", () => {
    for (const [motor, range] of Object.entries(REAL_FOLLOWER)) {
      expect(isMotorRangeComplete("robot", motor, range), motor).toBe(true);
    }
  });

  it("keeps a joint moved only half way short of green", () => {
    expect(isMotorRangeComplete("robot", "elbow_flex", 1100)).toBe(false);
    expect(motorRangeProgress("robot", "elbow_flex", 1100)).toBeGreaterThan(0.5);
  });

  it("never asks anyone to turn the wrist roll all the way round", () => {
    expect(isMotorRangeComplete("teleop", "wrist_roll", 0)).toBe(true);
    expect(isMotorRangeComplete("robot", "wrist_roll", 0)).toBe(true);
  });

  it("names joints in plain words", () => {
    expect(jointName("elbow_flex")).toBe("Elbow flex");
  });
});
