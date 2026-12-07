import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({
  invoke: vi.fn(),
  isTauri: vi.fn(() => false),
}));

import { fetchBusyAdvice } from "./index";

afterEach(() => {
  vi.unstubAllGlobals();
});

function stubFetch() {
  const fetchMock = vi.fn(async (url: string) => {
    if (url.endsWith("/api/auth/session")) {
      return { ok: true, status: 200, json: async () => ({ apiToken: "token" }) } as Response;
    }
    return { ok: true, status: 200, json: async () => ({ advice: null }) } as Response;
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

function adviceUrl(fetchMock: ReturnType<typeof stubFetch>): URL {
  const call = fetchMock.mock.calls.find(([url]) => String(url).includes("/api/busy-advice"));
  return new URL(String(call?.[0]));
}

describe("fetchBusyAdvice", () => {
  it("says when a chat load replaces the chat model loaded now", async () => {
    const fetchMock = stubFetch();
    await fetchBusyAdvice(12.5, { replacesChat: true });
    const url = adviceUrl(fetchMock);
    expect(url.searchParams.get("footprintGb")).toBe("12.5");
    expect(url.searchParams.get("replacesChat")).toBe("true");
  });

  it("asks without either for a Studio job with no footprint", async () => {
    const fetchMock = stubFetch();
    await fetchBusyAdvice(null);
    const url = adviceUrl(fetchMock);
    expect(url.search).toBe("");
  });
});
