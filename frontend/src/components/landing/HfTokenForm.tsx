import React, { useCallback, useEffect, useRef, useState } from "react";
import { CheckCircle2, ClipboardPaste, ExternalLink, Loader2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { useApi } from "@/contexts/ApiContext";
import { useHfAuth } from "@/contexts/HfAuthContext";
import { extractHfToken, HF_JOIN_URL, hfNewTokenUrl } from "@/lib/hfToken";

const NOTHING_COPIED =
  "Nothing to paste yet. On the Hugging Face page, click Copy next to the new key, then come back and click Paste and connect.";

const StepNumber: React.FC<{ n: number; done?: boolean }> = ({ n, done }) =>
  done ? (
    <CheckCircle2 className="w-6 h-6 text-green-400 flex-shrink-0" />
  ) : (
    <span className="w-6 h-6 rounded-full bg-amber-500/20 text-amber-200 text-xs font-semibold flex items-center justify-center flex-shrink-0">
      {n}
    </span>
  );

const HfTokenForm: React.FC<{ onSaved?: () => void }> = ({ onSaved }) => {
  const { refetch } = useHfAuth();
  const { baseUrl, fetchWithHeaders } = useApi();
  const [openedHf, setOpenedHf] = useState(false);
  const [typed, setTyped] = useState("");
  const [connecting, setConnecting] = useState(false);
  const [connectedAs, setConnectedAs] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const inFlight = useRef(false);

  const connect = useCallback(
    async (token: string) => {
      if (inFlight.current) return;
      inFlight.current = true;
      setConnecting(true);
      setError(null);
      try {
        const r = await fetchWithHeaders(`${baseUrl}/hf-auth/login`, {
          method: "POST",
          body: JSON.stringify({ token }),
        });
        const data = await r.json().catch(() => ({}));
        if (!r.ok) {
          throw new Error(
            typeof data?.detail === "string"
              ? data.detail
              : "Hugging Face did not accept that key. Click Open Hugging Face to make a new one, then copy it again."
          );
        }
        setTyped("");
        setConnectedAs(data.username ?? "you");
        await refetch();
        window.setTimeout(() => onSaved?.(), 1200);
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
      } finally {
        inFlight.current = false;
        setConnecting(false);
      }
    },
    [baseUrl, fetchWithHeaders, refetch, onSaved]
  );

  const pasteFromClipboard = useCallback(
    async (userClicked: boolean) => {
      if (!navigator.clipboard?.readText) {
        if (userClicked) setError("Press Ctrl+V to paste the key into the box below.");
        return;
      }
      try {
        const token = extractHfToken(await navigator.clipboard.readText());
        if (token) {
          await connect(token);
        } else if (userClicked) {
          setError(NOTHING_COPIED);
        }
      } catch {
        if (userClicked) setError("Press Ctrl+V to paste the key into the box below.");
      }
    },
    [connect]
  );

  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const token = extractHfToken(e.clipboardData?.getData("text"));
      if (!token) return;
      e.preventDefault();
      void connect(token);
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [connect]);

  useEffect(() => {
    if (!openedHf || connectedAs) return;
    const onBack = () => {
      if (document.visibilityState === "visible") void pasteFromClipboard(false);
    };
    window.addEventListener("focus", onBack);
    document.addEventListener("visibilitychange", onBack);
    return () => {
      window.removeEventListener("focus", onBack);
      document.removeEventListener("visibilitychange", onBack);
    };
  }, [openedHf, connectedAs, pasteFromClipboard]);

  const openHuggingFace = () => {
    window.open(hfNewTokenUrl(), "_blank", "noopener");
    setOpenedHf(true);
    setError(null);
  };

  if (connectedAs) {
    return (
      <div className="flex items-center gap-2 text-green-300 text-sm" role="status">
        <CheckCircle2 className="w-5 h-5" />
        Connected to Hugging Face as {connectedAs}.
      </div>
    );
  }

  return (
    <div className="space-y-4 text-sm" data-testid="hf-connect">
      <div className="flex gap-3">
        <StepNumber n={1} done={openedHf} />
        <div className="space-y-2 flex-1">
          <Button
            type="button"
            onClick={openHuggingFace}
            className="bg-amber-600 hover:bg-amber-700 text-white"
          >
            <ExternalLink className="w-4 h-4 mr-2" />
            Open Hugging Face
          </Button>
          <p className="text-gray-300">
            Sign in there. No account?{" "}
            <a href={HF_JOIN_URL} target="_blank" rel="noreferrer" className="underline hover:text-white">
              Make a free one
            </a>
            , then click Open Hugging Face again.
          </p>
        </div>
      </div>

      <div className="flex gap-3">
        <StepNumber n={2} />
        <p className="text-gray-300 flex-1">
          A page called <span className="font-semibold text-white">Create new Access Token</span> opens with
          everything filled in. Scroll down, click <span className="font-semibold text-white">Create token</span>,
          then click <span className="font-semibold text-white">Copy</span>.
        </p>
      </div>

      <div className="flex gap-3">
        <StepNumber n={3} />
        <div className="space-y-2 flex-1">
          <p className="text-gray-300">
            Come back to this page. Magnus Lab connects by itself. If your browser asks to see what you copied, click{" "}
            <span className="font-semibold text-white">Allow</span>.
          </p>
          <Button
            type="button"
            onClick={() => void pasteFromClipboard(true)}
            disabled={connecting}
            className={`bg-amber-600 hover:bg-amber-700 text-white ${openedHf ? "animate-pulse" : ""}`}
          >
            {connecting ? (
              <Loader2 className="w-4 h-4 mr-2 animate-spin" />
            ) : (
              <ClipboardPaste className="w-4 h-4 mr-2" />
            )}
            {connecting ? "Connecting..." : "Paste and connect"}
          </Button>
          <form
            onSubmit={(e) => {
              e.preventDefault();
              const token = extractHfToken(typed);
              if (token) void connect(token);
              else setError(NOTHING_COPIED);
            }}
            className="flex gap-2"
          >
            <Input
              type="password"
              placeholder="Or press Ctrl+V here"
              value={typed}
              onChange={(e) => setTyped(e.target.value)}
              className="bg-slate-900 border-slate-600 text-white placeholder:text-slate-500"
              disabled={connecting}
              autoComplete="off"
              aria-label="Hugging Face key"
            />
            {typed.trim() && (
              <Button type="submit" disabled={connecting} className="bg-amber-600 hover:bg-amber-700 text-white">
                Connect
              </Button>
            )}
          </form>
        </div>
      </div>

      {error && (
        <p className="text-sm text-red-300" role="alert">
          {error}
        </p>
      )}
    </div>
  );
};

export default HfTokenForm;
