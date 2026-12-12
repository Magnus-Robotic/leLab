export type ArmSetupState =
  | "ready"
  | "needs_wiggle"
  | "one_arm"
  | "missing"
  | "busy"
  | "error";

export interface ArmRoleView {
  role: "leader" | "follower";
  label: string;
  connected: boolean;
  message: string;
}

export interface ArmSetupStatus {
  state: ArmSetupState;
  message: string;
  note?: string;
  wiggle_role?: "leader" | "follower";
  candidate?: string;
  roles?: ArmRoleView[];
}

export type IdentifyState =
  | "idle"
  | "starting"
  | "waiting"
  | "done"
  | "failed"
  | "cancelled";

export interface IdentifyView {
  state: IdentifyState;
  role?: "leader" | "follower";
  message: string;
  ambiguous?: boolean;
}

export const LOOK_AGAIN_MS = 3000;
export const WIGGLE_POLL_MS = 300;

export function looksAgainBy(state: ArmSetupState): boolean {
  return state === "missing" || state === "one_arm" || state === "busy";
}

export function wiggleIsRunning(view: IdentifyView | null): boolean {
  return view?.state === "starting" || view?.state === "waiting";
}
