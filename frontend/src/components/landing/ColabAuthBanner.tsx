import React, { useCallback, useEffect, useState } from "react";
import { AlertCircle, ExternalLink, Loader2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { useApi } from "@/contexts/ApiContext";

export interface ColabAuthState {
  authenticated: boolean;
  installed: boolean;
  account: string | null;
  detail?: string;
}

/**
 * Sign in to Google Colab without a terminal.
 *
 * The Colab CLI's sign-in prints a URL and waits for a pasted code — the same
 * shape as the Hugging Face token box above, so a learner meets one familiar
 * pattern twice and never opens a command line. Once per machine: the token is
 * kept by the operating system's credential store.
 */
const ColabAuthBanner: React.FC<{
  auth: ColabAuthState | null;
  onChanged: () => void;
}> = ({ auth, onChanged }) => {
  const { baseUrl, fetchWithHeaders } = useApi();
  const [url, setUrl] = useState<string | null>(null);
  const [code, setCode] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (auth?.authenticated) {
      setUrl(null);
      setCode("");
    }
  }, [auth?.authenticated]);

  const begin = useCallback(async () => {
    setBusy(true);
    setError(null);
    try {
      const r = await fetchWithHeaders(`${baseUrl}/colab-auth/begin`, { method: "POST" });
      const body = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(body.detail || `HTTP ${r.status}`);
      setUrl(body.url);
      window.open(body.url, "_blank", "noopener");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }, [baseUrl, fetchWithHeaders]);

  const finish = useCallback(async () => {
    const trimmed = code.trim();
    if (!trimmed) return;
    setBusy(true);
    setError(null);
    try {
      const r = await fetchWithHeaders(`${baseUrl}/colab-auth/finish`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ code: trimmed }),
      });
      const body = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(body.detail || `HTTP ${r.status}`);
      setCode("");
      setUrl(null);
      onChanged();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }, [baseUrl, code, fetchWithHeaders, onChanged]);

  if (!auth || auth.authenticated) return null;

  return (
    <div
      data-testid="colab-auth-banner"
      className="bg-amber-950/40 border border-amber-700/60 rounded-lg p-4 mb-6"
    >
      <div className="flex items-start gap-3">
        <AlertCircle className="w-5 h-5 text-amber-400 flex-shrink-0 mt-0.5" />
        <div className="flex-1 space-y-3">
          <div>
            <p className="text-sm text-amber-100 font-medium">
              Sign in to Google to train on a free Colab GPU
            </p>
            <p className="text-xs text-amber-200/80 mt-1">
              {auth.installed
                ? "One time on this computer. Click below, pick your Google account, then paste the code it shows you."
                : "The Google Colab tool is not installed on this computer yet, so free GPU training is unavailable."}
            </p>
          </div>

          {auth.installed && (
            <div className="space-y-3">
              <Button
                type="button"
                onClick={begin}
                disabled={busy}
                data-testid="colab-signin-start"
                className="bg-amber-600 hover:bg-amber-500 text-white"
              >
                {busy && !url ? (
                  <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                ) : (
                  <ExternalLink className="w-4 h-4 mr-2" />
                )}
                Sign in to Google
              </Button>

              {url && (
                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    finish();
                  }}
                  className="space-y-2"
                >
                  <p className="text-xs text-amber-200/80">
                    A Google tab opened. After you approve, it shows a code — paste it here.
                    {" "}
                    <a
                      href={url}
                      target="_blank"
                      rel="noreferrer"
                      className="underline hover:text-amber-50"
                    >
                      Open the tab again
                    </a>
                  </p>
                  <div className="flex gap-2">
                    <Input
                      value={code}
                      onChange={(e) => setCode(e.target.value)}
                      placeholder="Paste the code from Google"
                      data-testid="colab-code-input"
                      className="bg-slate-900 border-amber-700/60 text-white"
                    />
                    <Button
                      type="submit"
                      disabled={busy || !code.trim()}
                      data-testid="colab-code-submit"
                      className="bg-amber-600 hover:bg-amber-500 text-white"
                    >
                      {busy ? <Loader2 className="w-4 h-4 animate-spin" /> : "Done"}
                    </Button>
                  </div>
                </form>
              )}
            </div>
          )}

          {error && <p className="text-xs text-red-300">{error}</p>}
        </div>
      </div>
    </div>
  );
};

export default ColabAuthBanner;
