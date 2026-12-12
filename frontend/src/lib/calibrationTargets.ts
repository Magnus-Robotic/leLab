export const FULL_TURN_MOTORS = ["wrist_roll"];

const SMALLEST_RANGE_ON_REAL_SO101_ARMS: Record<string, Record<string, number>> = {
  teleop: {
    shoulder_pan: 2455,
    shoulder_lift: 2364,
    elbow_flex: 2184,
    wrist_flex: 2143,
    gripper: 639,
  },
  robot: {
    shoulder_pan: 2455,
    shoulder_lift: 2364,
    elbow_flex: 2184,
    wrist_flex: 2143,
    gripper: 1399,
  },
};

const GREEN_AT_SHARE_OF_REAL_RANGE = 0.85;

export const JOINT_NAMES: Record<string, string> = {
  shoulder_pan: "Shoulder pan",
  shoulder_lift: "Shoulder lift",
  elbow_flex: "Elbow flex",
  wrist_flex: "Wrist flex",
  wrist_roll: "Wrist roll",
  gripper: "Gripper",
};

export function jointName(motor: string): string {
  return JOINT_NAMES[motor] ?? motor.replace(/_/g, " ");
}

export function motorRangeTarget(
  deviceType: string | null | undefined,
  motor: string
): number | null {
  if (!deviceType) return null;
  const real = SMALLEST_RANGE_ON_REAL_SO101_ARMS[deviceType]?.[motor];
  return real ? Math.round(real * GREEN_AT_SHARE_OF_REAL_RANGE) : null;
}

export function motorRangeProgress(
  deviceType: string | null | undefined,
  motor: string,
  rangeAchieved: number
): number {
  if (FULL_TURN_MOTORS.includes(motor)) return 1;
  const target = motorRangeTarget(deviceType, motor);
  if (!target) return 0;
  return Math.max(0, Math.min(1, rangeAchieved / target));
}

export function isMotorRangeComplete(
  deviceType: string | null | undefined,
  motor: string,
  rangeAchieved: number
): boolean {
  return motorRangeProgress(deviceType, motor, rangeAchieved) >= 1;
}
