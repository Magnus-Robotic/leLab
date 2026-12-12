import { describe, expect, it } from "vitest";
import { looksAgainBy, wiggleIsRunning } from "./armSetup";

describe("arm setup", () => {
  it("keeps looking while an arm is missing, so plugging it in is enough", () => {
    expect(looksAgainBy("missing")).toBe(true);
    expect(looksAgainBy("one_arm")).toBe(true);
    expect(looksAgainBy("busy")).toBe(true);
  });

  it("stops looking once both arms are found or the wiggle test takes over", () => {
    expect(looksAgainBy("ready")).toBe(false);
    expect(looksAgainBy("needs_wiggle")).toBe(false);
    expect(looksAgainBy("error")).toBe(false);
  });

  it("knows when the wiggle test is still listening", () => {
    expect(wiggleIsRunning({ state: "waiting", message: "" })).toBe(true);
    expect(wiggleIsRunning({ state: "starting", message: "" })).toBe(true);
    expect(wiggleIsRunning({ state: "done", message: "" })).toBe(false);
    expect(wiggleIsRunning(null)).toBe(false);
  });
});
