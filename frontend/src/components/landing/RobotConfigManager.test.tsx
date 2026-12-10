// @vitest-environment jsdom
import React, { act } from "react";
import { createRoot, Root } from "react-dom/client";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { TooltipProvider } from "@/components/ui/tooltip";
import { RobotRecord } from "@/hooks/useRobots";
import { resetTeleopAlignmentSession } from "@/lib/teleopAlignmentSession";
import RobotConfigManager from "./RobotConfigManager";

const fetchWithHeaders = vi.fn();
const navigate = vi.fn();
const toast = vi.fn();

vi.mock("react-router-dom", async () => {
  const actual = await vi.importActual<typeof import("react-router-dom")>(
    "react-router-dom",
  );
  return { ...actual, useNavigate: () => navigate };
});

vi.mock("@/contexts/ApiContext", () => ({
  useApi: () => ({
    baseUrl: "http://localhost:8000",
    fetchWithHeaders,
  }),
}));

vi.mock("@/hooks/use-toast", () => ({
  useToast: () => ({ toast }),
}));

const robot = (name: string): RobotRecord => ({
  name,
  leader_port: "COM3",
  follower_port: "COM4",
  leader_config: "magnus_L1",
  follower_config: "magnus_F1",
  cameras: [],
  is_clean: true,
});

const okResponse = {
  ok: true,
  json: async () => ({ success: true, message: "started" }),
};

const failResponse = {
  ok: true,
  json: async () => ({ success: false, message: "arm not connected" }),
};

let host: HTMLDivElement;
let root: Root;

function renderManager(record: RobotRecord) {
  act(() => {
    root.render(
      <MemoryRouter initialEntries={["/"]}>
        <TooltipProvider>
          <RobotConfigManager
            selectedName={record.name}
            selectedRecord={record}
            availableNames={[record.name]}
            isLoading={false}
            selectRobot={vi.fn()}
            createRobot={vi.fn(async () => true)}
            deleteRobot={vi.fn(async () => true)}
          />
        </TooltipProvider>
      </MemoryRouter>,
    );
  });
}

function buttonNamed(name: string) {
  return [...document.querySelectorAll("button")].find(
    (b) => b.textContent?.replace(/\s+/g, " ").trim() === name,
  );
}

function click(el: Element) {
  act(() => {
    el.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  });
}

function press(key: string) {
  const target =
    document.querySelector("[role='dialog']") || document.activeElement || document.body;
  act(() => {
    target.dispatchEvent(
      new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true }),
    );
  });
}

beforeEach(() => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  resetTeleopAlignmentSession();
  fetchWithHeaders.mockReset();
  fetchWithHeaders.mockResolvedValue(okResponse);
  navigate.mockReset();
  toast.mockReset();
  host = document.createElement("div");
  document.body.appendChild(host);
  root = createRoot(host);
});

afterEach(() => {
  act(() => root.unmount());
  host.remove();
});

test("Teleoperation does not call /move-arm until alignment is ticked and confirmed", async () => {
  renderManager(robot("alpha"));
  click(buttonNamed("Teleoperation")!);
  await act(async () => {});
  expect(fetchWithHeaders).not.toHaveBeenCalled();
  expect(document.body.textContent).toMatch(/leader/i);
  expect(document.body.textContent).toMatch(/follower/i);
  expect(document.body.textContent).toMatch(/jerk/i);
  expect(document.body.textContent).toMatch(/damaged/i);

  click(buttonNamed("Start teleoperation")!);
  await act(async () => {});
  expect(fetchWithHeaders).not.toHaveBeenCalled();

  const box = document.querySelector('[role="checkbox"]') as HTMLElement;
  expect(box).toBeTruthy();
  click(box);
  click(buttonNamed("Start teleoperation")!);
  await act(async () => {});
  expect(fetchWithHeaders).toHaveBeenCalledTimes(1);
  expect(String(fetchWithHeaders.mock.calls[0][0])).toMatch(/\/move-arm$/);
});

test("alignment gate is shown once per robot in a Magnus Lab session", async () => {
  const record = robot("bravo");
  renderManager(record);
  click(buttonNamed("Teleoperation")!);
  await act(async () => {});
  click(document.querySelector('[role="checkbox"]') as HTMLElement);
  click(buttonNamed("Start teleoperation")!);
  await act(async () => {});
  expect(fetchWithHeaders).toHaveBeenCalledTimes(1);

  click(buttonNamed("Teleoperation")!);
  await act(async () => {});
  expect(fetchWithHeaders).toHaveBeenCalledTimes(2);
  expect(document.querySelector('[role="dialog"]')).toBeNull();
});

test("cancelling the alignment modal calls nothing and stays on landing", async () => {
  renderManager(robot("charlie"));
  click(buttonNamed("Teleoperation")!);
  await act(async () => {});
  expect(document.querySelector('[role="dialog"]')).toBeTruthy();
  click(buttonNamed("Cancel")!);
  await act(async () => {});
  expect(fetchWithHeaders).not.toHaveBeenCalled();
  expect(navigate).not.toHaveBeenCalled();
  expect(buttonNamed("Teleoperation")).toBeTruthy();
});

test("Enter confirms after the checkbox and Escape cancels", async () => {
  renderManager(robot("delta"));
  click(buttonNamed("Teleoperation")!);
  await act(async () => {});
  press("Enter");
  await act(async () => {});
  expect(fetchWithHeaders).not.toHaveBeenCalled();

  click(document.querySelector('[role="checkbox"]') as HTMLElement);
  press("Enter");
  await act(async () => {});
  expect(fetchWithHeaders).toHaveBeenCalledTimes(1);

  fetchWithHeaders.mockClear();
  navigate.mockClear();
  renderManager(robot("echo"));
  click(buttonNamed("Teleoperation")!);
  await act(async () => {});
  press("Escape");
  await act(async () => {});
  expect(fetchWithHeaders).not.toHaveBeenCalled();
  expect(navigate).not.toHaveBeenCalled();
  expect(document.querySelector('[role="dialog"]')).toBeNull();
});

test("HTTP 200 with success false still does not navigate after the gate", async () => {
  fetchWithHeaders.mockResolvedValue(failResponse);
  renderManager(robot("foxtrot"));
  click(buttonNamed("Teleoperation")!);
  await act(async () => {});
  click(document.querySelector('[role="checkbox"]') as HTMLElement);
  click(buttonNamed("Start teleoperation")!);
  await act(async () => {});
  expect(fetchWithHeaders).toHaveBeenCalledTimes(1);
  expect(navigate).not.toHaveBeenCalled();
  expect(toast).toHaveBeenCalledWith(
    expect.objectContaining({ title: "Error Starting Teleoperation" }),
  );
});
