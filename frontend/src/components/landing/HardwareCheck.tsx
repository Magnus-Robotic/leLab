import React, { useCallback, useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, Info, Loader2, RefreshCw, XCircle } from "lucide-react";
import { Button } from "@/components/ui/button";
import { useApi } from "@/contexts/ApiContext";
import { useToast } from "@/hooks/use-toast";
import type { RobotRecord } from "@/hooks/useRobots";
import { useHfAuth } from "@/contexts/HfAuthContext";
import HfAuthDialog from "./HfAuthDialog";

type RowState = "pass" | "warn" | "fail" | "info";

interface Row {
  key: string;
  name: string;
  state: RowState;
  message: string;
  note?: string;
  action?: "connect_hf";
}

interface ArmResult {
  label: string;
  ok: boolean;
  busy?: boolean;
  message: string;
}

interface CheckResponse {
  torch: { state: RowState; message: string; torch_version?: string | null };
  hf: { state: RowState; message: string; action?: "connect_hf" };
  usb_power?: { state: RowState; message: string } | null;
  arms: ArmResult[];
  sessions: Record<string, boolean>;
}

const ICONS: Record<RowState, React.ReactNode> = {
  pass: <CheckCircle2 className="w-4 h-4 text-green-400 flex-shrink-0 mt-0.5" />,
  warn: <AlertTriangle className="w-4 h-4 text-amber-400 flex-shrink-0 mt-0.5" />,
  fail: <XCircle className="w-4 h-4 text-red-400 flex-shrink-0 mt-0.5" />,
  info: <Info className="w-4 h-4 text-gray-400 flex-shrink-0 mt-0.5" />,
};

const capitalize = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

async function cameraRow(): Promise<Row> {
  const media = navigator.mediaDevices;
  if (!media?.enumerateDevices) {
    return {
      key: "cameras",
      name: "Cameras",
      state: "warn",
      message: "This browser can't use cameras. Open Magnus Lab in Chrome or Edge.",
    };
  }
  try {
    const perms = (navigator as Navigator & { permissions?: Permissions }).permissions;
    const access = await perms?.query({ name: "camera" as PermissionName });
    if (access?.state === "denied") {
      return {
        key: "cameras",
        name: "Cameras",
        state: "fail",
        message: "The browser is blocking the camera. Click the camera icon in the address bar and choose Allow.",
      };
    }
  } catch {
    /* Firefox and Safari can't query camera permission; enumerate below still works */
  }
  const count = (await media.enumerateDevices()).filter((d) => d.kind === "videoinput").length;
  if (count === 0) {
    return {
      key: "cameras",
      name: "Cameras",
      state: "warn",
      message: "No camera found. Plug in a USB camera to record video.",
    };
  }
  return {
    key: "cameras",
    name: "Cameras",
    state: "pass",
    message: count === 1 ? "1 camera found." : `${count} cameras found.`,
  };
}

function rowsFrom(data: CheckResponse): Row[] {
  const rows: Row[] = data.arms.map((arm) => ({
    key: arm.label,
    name: capitalize(arm.label),
    state: arm.ok ? "pass" : "fail",
    message: arm.message,
  }));
  if (data.usb_power) {
    rows.push({ key: "usb_power", name: "USB power", state: data.usb_power.state, message: data.usb_power.message });
  }
  rows.push({
    key: "torch",
    name: "Training",
    state: data.torch.state,
    message: data.torch.message,
    note: data.torch.torch_version ? `PyTorch ${data.torch.torch_version}` : undefined,
  });
  rows.push({
    key: "hf",
    name: "Hugging Face",
    state: data.hf.state,
    message: data.hf.message,
    action: data.hf.action,
  });
  return rows;
}

const HardwareCheck: React.FC<{ robot: RobotRecord | null }> = ({ robot }) => {
  const { baseUrl, fetchWithHeaders } = useApi();
  const { toast } = useToast();
  const [rows, setRows] = useState<Row[]>([]);
  const [checking, setChecking] = useState(false);
  const [resetting, setResetting] = useState(false);
  const [failed, setFailed] = useState(false);
  const [connectOpen, setConnectOpen] = useState(false);
  const { auth } = useHfAuth();

  const robotName = robot?.name ?? "";

  const runCheck = useCallback(async () => {
    setChecking(true);
    setFailed(false);
    try {
      const params = new URLSearchParams();
      if (robotName) params.set("robot_name", robotName);
      const res = await fetchWithHeaders(`${baseUrl}/hardware/check?${params.toString()}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data: CheckResponse = await res.json();
      setRows([...rowsFrom(data), await cameraRow()]);
    } catch {
      setFailed(true);
    } finally {
      setChecking(false);
    }
  }, [baseUrl, fetchWithHeaders, robotName]);

  useEffect(() => {
    if (auth.status === "loading") return;
    void runCheck();
  }, [runCheck, auth.status]);

  const resetHardware = async () => {
    setResetting(true);
    try {
      const res = await fetchWithHeaders(`${baseUrl}/hardware/reset`, { method: "POST" });
      const data = await res.json();
      toast({ title: "Hardware connection reset", description: data.message });
    } catch {
      toast({
        title: "Could not reach Magnus Lab",
        description: "Close this tab and run Start Magnus Lab again.",
        variant: "destructive",
      });
    } finally {
      setResetting(false);
      void runCheck();
    }
  };

  const problems = rows.filter((r) => r.state === "fail").length;

  return (
    <section className="bg-gray-900 rounded-lg border border-gray-800 p-4 mb-6" data-testid="hardware-check">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
        <div>
          <h3 className="font-semibold text-lg">This computer</h3>
          <p className="text-sm text-gray-400">
            {checking
              ? "Checking..."
              : failed
                ? "Could not run the check."
                : problems === 0
                  ? "Ready."
                  : problems === 1
                    ? "1 thing needs fixing."
                    : `${problems} things need fixing.`}
          </p>
        </div>
        <div className="flex gap-2">
          <Button
            variant="outline"
            size="sm"
            onClick={() => void runCheck()}
            disabled={checking}
            className="bg-gray-800 border-gray-600 text-white hover:bg-gray-700"
          >
            {checking ? <Loader2 className="w-4 h-4 mr-2 animate-spin" /> : <RefreshCw className="w-4 h-4 mr-2" />}
            Check again
          </Button>
          <Button
            variant="outline"
            size="sm"
            onClick={() => void resetHardware()}
            disabled={resetting}
            className="bg-gray-800 border-gray-600 text-white hover:bg-gray-700"
          >
            {resetting && <Loader2 className="w-4 h-4 mr-2 animate-spin" />}
            Reset hardware connection
          </Button>
        </div>
      </div>
      {!robot && !checking && (
        <p className="text-sm text-gray-400 mb-2">Pick a robot above to check its arms.</p>
      )}
      <ul className="grid gap-2 sm:grid-cols-2">
        {rows.map((row) => (
          <li key={row.key} className="flex items-start gap-2 text-sm" data-state={row.state}>
            {ICONS[row.state]}
            <div className="min-w-0">
              <span className="font-medium text-white">{row.name}</span>
              {row.note && <span className="text-gray-500"> · {row.note}</span>}
              <p className="text-gray-300 break-words">{row.message}</p>
              {row.action === "connect_hf" && (
                <Button
                  size="sm"
                  onClick={() => setConnectOpen(true)}
                  className="mt-1 bg-amber-600 hover:bg-amber-700 text-white"
                >
                  Connect Hugging Face
                </Button>
              )}
            </div>
          </li>
        ))}
      </ul>
      <HfAuthDialog open={connectOpen} onOpenChange={setConnectOpen} />
    </section>
  );
};

export default HardwareCheck;
