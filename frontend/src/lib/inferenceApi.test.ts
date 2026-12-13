import { describe, expect, it } from "vitest";
import { InferenceStatus, runFailure } from "./inferenceApi";

const ended = (extra: Partial<InferenceStatus>): InferenceStatus => ({
  inference_active: false,
  started_at: null,
  rollout_started_at: null,
  elapsed_s: 0,
  rollout_elapsed_s: 0,
  duration_s: 30,
  policy_ref: "me/repo@checkpoints/001000",
  log_path: "C:/logs/1.log",
  exited: true,
  ...extra,
});

describe("runFailure", () => {
  it("reports a crashed run as a failure with its reason, not as finished", () => {
    const failure = runFailure(
      ended({ exit_code: 1, outcome: "failed", error: "DecodingError: bad", hint: "Update." }),
    );
    expect(failure).toEqual({ hint: "Update.", error: "DecodingError: bad", logPath: "C:/logs/1.log" });
  });

  it("treats a clean exit and a cleanup warning as a run that happened", () => {
    expect(runFailure(ended({ exit_code: 0, outcome: "ok" }))).toBeNull();
    expect(runFailure(ended({ exit_code: 1, outcome: "ran_with_warning" }))).toBeNull();
  });

  it("falls back to the exit code when the server sends no outcome", () => {
    expect(runFailure(ended({ exit_code: 2 }))).not.toBeNull();
    expect(runFailure(ended({ exit_code: 0 }))).toBeNull();
  });

  it("says nothing while the run is still going", () => {
    expect(runFailure({ ...ended({}), exited: undefined, inference_active: true })).toBeNull();
  });
});
