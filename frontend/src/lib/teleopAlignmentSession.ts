const confirmedRobotNames = new Set<string>();

export function hasConfirmedTeleopAlignment(robotName: string): boolean {
  return confirmedRobotNames.has(robotName);
}

export function rememberTeleopAlignment(robotName: string): void {
  confirmedRobotNames.add(robotName);
}

export function resetTeleopAlignmentSession(): void {
  confirmedRobotNames.clear();
}
