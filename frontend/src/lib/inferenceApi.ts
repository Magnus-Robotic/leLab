import { Fetcher, apiRequest } from "./apiClient";

export interface StartInferenceRequest {
  robot_name?: string;
  follower_port: string;
  follower_config: string;
  policy_ref: string;
  task: string;
  cameras: Record<string, {
    type: string;
    camera_index?: number;
    width: number;
    height: number;
    fps?: number;
  }>;
  duration_s: number;
}

export interface InferenceStatus {
  inference_active: boolean;
  started_at: number | null;
  rollout_started_at: number | null;
  elapsed_s: number;
  rollout_elapsed_s: number;
  duration_s: number | null;
  policy_ref: string | null;
  log_path: string | null;
  exited?: boolean;
  exit_code?: number | null;
  outcome?: "ok" | "ran_with_warning" | "failed";
  error?: string | null;
  hint?: string | null;
  device?: string | null;
}

export async function startInference(
  baseUrl: string,
  fetcher: Fetcher,
  request: StartInferenceRequest,
): Promise<{ message: string; log_path: string }> {
  return apiRequest<{ message: string; log_path: string }>(
    baseUrl,
    fetcher,
    "/start-inference",
    { method: "POST", body: request, action: "Start inference" },
  );
}

export async function stopInference(
  baseUrl: string,
  fetcher: Fetcher,
): Promise<{ message: string }> {
  return apiRequest<{ message: string }>(baseUrl, fetcher, "/stop-inference", {
    method: "POST",
    action: "Stop inference",
  });
}

export async function getInferenceStatus(
  baseUrl: string,
  fetcher: Fetcher,
  signal?: AbortSignal,
): Promise<InferenceStatus> {
  return apiRequest<InferenceStatus>(baseUrl, fetcher, "/inference-status", {
    signal,
    action: "Get inference status",
  });
}

export interface RunFailure {
  hint: string | null;
  error: string | null;
  logPath: string | null;
}

export function runFailure(status: InferenceStatus): RunFailure | null {
  if (!status.exited) return null;
  const failed =
    status.outcome === "failed" ||
    (status.outcome === undefined && status.exit_code !== 0);
  if (!failed) return null;
  return {
    hint: status.hint ?? null,
    error: status.error ?? null,
    logPath: status.log_path ?? null,
  };
}

export const SLOW_COMPUTER_NOTE =
  "This computer has no graphics card the model can use, so it runs on the processor. " +
  "The arm will move slowly, in small steps. That is expected here.";
