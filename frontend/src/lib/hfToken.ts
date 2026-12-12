const HF_TOKEN_PATTERN = /hf_[A-Za-z0-9]{20,}/;

export function extractHfToken(text: string | null | undefined): string | null {
  if (!text) return null;
  const match = text.replace(/\s+/g, "").match(HF_TOKEN_PATTERN);
  return match ? match[0] : null;
}

function tokenNameStamp(now: Date): string {
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}-${pad(now.getHours())}${pad(now.getMinutes())}`;
}

export function hfNewTokenUrl(now: Date = new Date()): string {
  const params = new URLSearchParams({
    tokenType: "write",
    displayName: `Magnus-Lab-${tokenNameStamp(now)}`,
  });
  return `https://huggingface.co/settings/tokens/new?${params.toString()}`;
}

export const HF_JOIN_URL = "https://huggingface.co/join";
