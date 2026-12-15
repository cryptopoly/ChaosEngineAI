import { beforeEach, describe, expect, it, vi } from "vitest";
import { hubStatsItems, loadHubStats, resetHubStatsCache } from "../useHubStatsItems";

const getHfStats = vi.fn();
vi.mock("../../api/models", () => ({ getHfStats: (...args: unknown[]) => getHfStats(...args) }));

const t = (_key: string, options: { defaultValue: string }) => options.defaultValue;

describe("hubStatsItems()", () => {
  it("gives the release date, likes and all-time downloads, compactly", () => {
    const items = hubStatsItems(
      { likes: 1519, downloads: 100, downloadsAllTime: 1273367, createdAt: "2025-03-04T05:06:07.000Z" }, t, "en",
    );
    expect(items.map((item) => item.label)).toEqual(["On Hugging Face since", "Likes", "Downloads, all time"]);
    expect(items[0].value).toContain("2025");
    expect(items[1].value).toBe("1.5K");
    expect(items[2].value).toBe("1.3M");
  });

  it("falls back to the last 30 days when there is no all-time count", () => {
    const items = hubStatsItems({ likes: 2, downloads: 900, downloadsAllTime: 0 }, t, "en");
    expect(items.map((item) => item.label)).toEqual(["Likes", "Downloads, last 30 days"]);
  });

  it("shows only what is known", () => {
    expect(hubStatsItems(undefined, t, "en")).toEqual([]);
    expect(hubStatsItems({ createdAt: "not a date" }, t, "en")).toEqual([]);
  });
});

describe("loadHubStats()", () => {
  beforeEach(() => {
    resetHubStatsCache();
    getHfStats.mockReset();
  });

  it("reads once and shares the answer", async () => {
    getHfStats.mockResolvedValue({ fetchedAt: "x", repos: { "o/a": { likes: 1 } } });
    await loadHubStats();
    await loadHubStats();
    expect(getHfStats).toHaveBeenCalledTimes(1);
  });

  it("does not keep an empty answer or a failure, so a later row asks again", async () => {
    getHfStats.mockResolvedValueOnce({ fetchedAt: null, repos: {} }).mockRejectedValueOnce(new Error("offline"));
    expect(await loadHubStats()).toEqual({});
    expect(await loadHubStats()).toEqual({});
    getHfStats.mockResolvedValueOnce({ fetchedAt: "x", repos: { "o/a": { likes: 1 } } });
    expect(await loadHubStats()).toEqual({ "o/a": { likes: 1 } });
  });
});
