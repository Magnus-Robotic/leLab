import { describe, expect, it } from "vitest";
import { extractHfToken, hfNewTokenUrl } from "./hfToken";

const TOKEN = "hf_AbCdEfGhIjKlMnOpQrStUvWxYz012345";

describe("extractHfToken", () => {
  it("finds the key in whatever was copied", () => {
    expect(extractHfToken(TOKEN)).toBe(TOKEN);
    expect(extractHfToken(`  ${TOKEN}\n`)).toBe(TOKEN);
    expect(extractHfToken(`Your token: ${TOKEN}`)).toBe(TOKEN);
  });

  it("joins a key that was split across lines when copied", () => {
    expect(extractHfToken(`${TOKEN.slice(0, 12)}\n${TOKEN.slice(12)}`)).toBe(TOKEN);
  });

  it("ignores anything that is not a key", () => {
    expect(extractHfToken("")).toBeNull();
    expect(extractHfToken(null)).toBeNull();
    expect(extractHfToken("hello")).toBeNull();
    expect(extractHfToken("hf_short")).toBeNull();
  });
});

describe("hfNewTokenUrl", () => {
  it("opens a write key with its name already filled in", () => {
    const url = new URL(hfNewTokenUrl(new Date(2026, 11, 11, 9, 5)));
    expect(url.origin + url.pathname).toBe("https://huggingface.co/settings/tokens/new");
    expect(url.searchParams.get("tokenType")).toBe("write");
    expect(url.searchParams.get("displayName")).toBe("Magnus-Lab-20261211-0905");
  });
});
