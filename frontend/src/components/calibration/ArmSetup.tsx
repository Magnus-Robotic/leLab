import React, { useCallback, useEffect, useRef, useState } from "react";
import { ArrowLeftRight, CheckCircle2, Hand, Loader2, XCircle } from "lucide-react";
import { Button } from "@/components/ui/button";
import { useApi } from "@/contexts/ApiContext";
import {
  ArmSetupStatus,
  IdentifyView,
  LOOK_AGAIN_MS,
  WIGGLE_POLL_MS,
  looksAgainBy,
  wiggleIsRunning,
} from "@/lib/armSetup";

interface ArmSetupProps {
  robotName: string;
  paused: boolean;
  onArmsChanged: (ready: boolean) => void;
}

const ArmSetup: React.FC<ArmSetupProps> = ({ robotName, paused, onArmsChanged }) => {
  const { baseUrl, fetchWithHeaders } = useApi();
  const [status, setStatus] = useState<ArmSetupStatus | null>(null);
  const [wiggle, setWiggle] = useState<IdentifyView | null>(null);
  const [note, setNote] = useState<string>("");
  const [working, setWorking] = useState(false);
  const wiggleStarted = useRef(false);
  const robotPath = `${baseUrl}/robots/${encodeURIComponent(robotName)}/arms`;

  const report = useCallback(
    (next: ArmSetupStatus) => {
      setStatus(next);
      if (next.note) setNote(next.note);
      onArmsChanged(next.state === "ready");
    },
    [onArmsChanged]
  );

  const look = useCallback(async () => {
    try {
      const res = await fetchWithHeaders(robotPath);
      const next: ArmSetupStatus = await res.json();
      if (!res.ok) {
        report({ state: "error", message: (next as { message?: string }).message || "Could not look for the arms." });
        return;
      }
      report(next);
    } catch {
      report({ state: "error", message: "Could not reach Magnus Lab. Close this tab and run Start Magnus Lab again." });
    }
  }, [fetchWithHeaders, robotPath, report]);

  const startWiggle = useCallback(async () => {
    wiggleStarted.current = true;
    try {
      const res = await fetchWithHeaders(`${robotPath}/identify`, { method: "POST" });
      const view = await res.json();
      if (view.status) {
        report(view.status);
        wiggleStarted.current = false;
        return;
      }
      setWiggle(view);
    } catch {
      wiggleStarted.current = false;
    }
  }, [fetchWithHeaders, robotPath, report]);

  useEffect(() => {
    if (paused) return;
    void look();
  }, [look, paused]);

  useEffect(() => {
    if (paused || !status || !looksAgainBy(status.state)) return;
    const timer = setTimeout(() => void look(), LOOK_AGAIN_MS);
    return () => clearTimeout(timer);
  }, [status, look, paused]);

  useEffect(() => {
    if (status?.state === "needs_wiggle" && !wiggleStarted.current) void startWiggle();
  }, [status, startWiggle]);

  useEffect(() => {
    if (!wiggleIsRunning(wiggle)) return;
    const timer = setTimeout(async () => {
      try {
        const res = await fetchWithHeaders(`${baseUrl}/arms/identify`);
        const view: IdentifyView = await res.json();
        setWiggle(view);
        if (view.state === "done") {
          wiggleStarted.current = false;
          setNote(view.message);
          void look();
        }
      } catch {
        /* the next poll tries again */
      }
    }, WIGGLE_POLL_MS);
    return () => clearTimeout(timer);
  }, [wiggle, baseUrl, fetchWithHeaders, look]);

  useEffect(() => {
    return () => {
      if (wiggleStarted.current) {
        void fetchWithHeaders(`${baseUrl}/arms/identify/cancel`, { method: "POST" }).catch(() => undefined);
      }
    };
  }, [baseUrl, fetchWithHeaders]);

  const assign = async (role: "leader" | "follower") => {
    if (!status?.candidate) return;
    setWorking(true);
    try {
      const res = await fetchWithHeaders(`${robotPath}/assign`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ candidate: status.candidate, role }),
      });
      const next = await res.json();
      if (!res.ok) {
        setNote(next.message || "That arm is no longer connected.");
        void look();
        return;
      }
      report(next);
    } finally {
      setWorking(false);
    }
  };

  const swap = async () => {
    setWorking(true);
    try {
      const res = await fetchWithHeaders(`${robotPath}/swap`, { method: "POST" });
      report(await res.json());
    } finally {
      setWorking(false);
    }
  };

  const tryWiggleAgain = () => {
    setWiggle(null);
    setNote("");
    void startWiggle();
  };

  if (!status) {
    return (
      <div className="flex items-center gap-2 text-slate-300 text-sm" data-testid="arm-setup">
        <Loader2 className="w-4 h-4 animate-spin" />
        Looking for the arms...
      </div>
    );
  }

  const wiggling = wiggleIsRunning(wiggle) || (status.state === "needs_wiggle" && !wiggle);
  const wiggleFailed = wiggle?.state === "failed";

  return (
    <div className="space-y-3" data-testid="arm-setup" data-state={wiggling ? "wiggle" : status.state}>
      <div className="text-sm font-medium text-slate-300">Arms</div>

      {wiggling && (
        <div className="rounded-lg border border-blue-500/60 bg-blue-950/40 p-4 flex gap-3 items-start">
          <Hand className="w-8 h-8 text-blue-300 flex-shrink-0 animate-pulse" />
          <div>
            <p className="text-lg font-semibold text-white" data-testid="arm-instruction">
              {wiggle?.message || status.message}
            </p>
            <p className="text-sm text-slate-300 mt-1">Move it gently for a few seconds. Leave the other arm still.</p>
          </div>
        </div>
      )}

      {wiggleFailed && (
        <div className="rounded-lg border border-amber-600 bg-amber-950/40 p-4 space-y-2">
          <p className="text-amber-100">{wiggle?.message}</p>
          <Button onClick={tryWiggleAgain} className="bg-blue-600 hover:bg-blue-700 text-white">
            Try again
          </Button>
        </div>
      )}

      {!wiggling && !wiggleFailed && status.state === "ready" && (
        <ul className="space-y-1">
          {(status.roles ?? []).map((role) => (
            <li key={role.role} className="flex items-center gap-2 text-sm text-slate-200">
              <CheckCircle2 className="w-4 h-4 text-green-400" />
              {role.role === "leader" ? "Leader arm (the one you move)" : "Follower arm (the robot)"} connected
            </li>
          ))}
        </ul>
      )}

      {!wiggling && !wiggleFailed && status.state === "one_arm" && (
        <div className="rounded-lg border border-slate-600 bg-slate-900/50 p-4 space-y-3">
          <p className="text-slate-100">{status.message}</p>
          <div className="flex flex-col sm:flex-row gap-2">
            <Button disabled={working} onClick={() => void assign("leader")} className="bg-blue-600 hover:bg-blue-700 text-white">
              It's the leader arm (the one I move)
            </Button>
            <Button disabled={working} onClick={() => void assign("follower")} className="bg-blue-600 hover:bg-blue-700 text-white">
              It's the follower arm (the robot)
            </Button>
          </div>
        </div>
      )}

      {!wiggling && !wiggleFailed && ["missing", "busy", "error"].includes(status.state) && (
        <div className="rounded-lg border border-red-700 bg-red-950/40 p-4 flex gap-3 items-start">
          <XCircle className="w-5 h-5 text-red-400 flex-shrink-0 mt-0.5" />
          <div>
            <p className="text-red-100" data-testid="arm-problem">{status.message}</p>
            {status.state !== "error" && (
              <p className="text-xs text-slate-400 mt-1">This updates by itself when it's fixed.</p>
            )}
          </div>
        </div>
      )}

      {note && !wiggling && <p className="text-sm text-slate-300">{note}</p>}

      {status.state === "ready" && !wiggling && (
        <Button
          variant="ghost"
          size="sm"
          disabled={working}
          onClick={() => void swap()}
          className="text-slate-400 hover:text-white hover:bg-slate-700 px-2"
        >
          <ArrowLeftRight className="w-4 h-4 mr-2" />
          Swap leader and follower
        </Button>
      )}
    </div>
  );
};

export default ArmSetup;
