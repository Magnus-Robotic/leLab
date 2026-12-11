import React, { useState } from "react";
import { ExternalLink, Loader2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { useApi } from "@/contexts/ApiContext";
import { useHfAuth } from "@/contexts/HfAuthContext";

export const HF_JOIN_URL = "https://huggingface.co/join";
export const HF_NEW_TOKEN_URL =
  "https://huggingface.co/settings/tokens/new?tokenType=write&description=LeLab";

const StepLink: React.FC<{ href: string; children: React.ReactNode }> = ({
  href,
  children,
}) => (
  <a
    href={href}
    target="_blank"
    rel="noreferrer"
    className="underline hover:text-white inline-flex items-center gap-1"
  >
    {children}
    <ExternalLink className="w-3 h-3" />
  </a>
);

const HfTokenForm: React.FC<{ onSaved?: () => void }> = ({ onSaved }) => {
  const { refetch } = useHfAuth();
  const { baseUrl, fetchWithHeaders } = useApi();
  const [token, setToken] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleSave = async () => {
    const trimmed = token.trim();
    if (!trimmed) return;
    setSubmitting(true);
    setError(null);
    try {
      const r = await fetchWithHeaders(`${baseUrl}/hf-auth/login`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ token: trimmed }),
      });
      if (!r.ok) {
        throw new Error(
          "That token didn't work. Copy it again from Hugging Face and paste the whole thing (it starts with hf_)."
        );
      }
      setToken("");
      await refetch();
      onSaved?.();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="space-y-3 text-sm">
      <ol className="list-decimal pl-5 space-y-1">
        <li>
          No Hugging Face account yet?{" "}
          <StepLink href={HF_JOIN_URL}>Make a free one</StepLink>.
        </li>
        <li>
          <StepLink href={HF_NEW_TOKEN_URL}>Create a token</StepLink>: keep{" "}
          <span className="font-semibold">Write</span> selected, click{" "}
          <span className="font-semibold">Create token</span>, then{" "}
          <span className="font-semibold">Copy</span>.
        </li>
        <li>Paste it here and click Save.</li>
      </ol>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          handleSave();
        }}
        className="flex gap-2"
      >
        <Input
          type="password"
          placeholder="hf_..."
          value={token}
          onChange={(e) => setToken(e.target.value)}
          className="bg-slate-900 border-slate-600 text-white placeholder:text-slate-500"
          disabled={submitting}
          autoComplete="off"
          aria-label="Hugging Face token"
        />
        <Button
          type="submit"
          disabled={submitting || !token.trim()}
          className="bg-amber-600 hover:bg-amber-700 text-white"
        >
          {submitting ? (
            <>
              <Loader2 className="w-4 h-4 mr-2 animate-spin" />
              Saving…
            </>
          ) : (
            "Save"
          )}
        </Button>
      </form>
      {error && <p className="text-xs text-red-300">{error}</p>}
    </div>
  );
};

export default HfTokenForm;
