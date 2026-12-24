import { describe, expect, it } from "vitest";
import type { DownloadStatus } from "../../api";
import { downloadProgressLabel, downloadProgressPercent, downloadSizeTooltip, knownDownloadTotalGb, downloadRate } from "../downloads";

function row(partial: Partial<DownloadStatus>): DownloadStatus {
  return { repo: "a/b", state: "downloading", progress: 0, downloadedGb: 0, totalGb: 10, error: null, ...partial };
}

describe("downloadProgressPercent()", () => {
  it("rounds the progress to a percent", () => {
    expect(downloadProgressPercent(row({ progress: 0.426, downloadedGb: 4.26 }))).toBe(43);
  });
  it("shows at least 1 % once bytes arrived, 0 % before", () => {
    expect(downloadProgressPercent(row({ progress: 0.001, downloadedGb: 0.01 }))).toBe(1);
    expect(downloadProgressPercent(row({}))).toBe(0);
  });
  it("never shows 100 % until the download completed", () => {
    expect(downloadProgressPercent(row({ progress: 1, downloadedGb: 10 }))).toBe(99);
    expect(downloadProgressPercent(row({ state: "completed", progress: 1 }))).toBe(100);
  });
  it("keeps the percent of a paused download", () => {
    expect(downloadProgressPercent(row({ state: "cancelled", progress: 0.5, downloadedGb: 5 }))).toBe(50);
  });
  it("is indeterminate without a known total or a record", () => {
    expect(downloadProgressPercent(row({ totalGb: null, downloadedGb: 2 }))).toBeNull();
    expect(downloadProgressPercent(null)).toBeNull();
  });
});

describe("a lost connection", () => {
  it("is said while the download tries again, and only then", () => {
    expect(downloadProgressLabel(row({ progress: 0.4, downloadedGb: 4, retrying: true }))).toBe("Connection lost, trying again");
    expect(downloadProgressLabel(row({ progress: 0.4, downloadedGb: 4 }))).toBe("Downloading 40%");
    expect(downloadProgressLabel(row({ state: "cancelled", progress: 0.4, downloadedGb: 4, retrying: true }))).toBe("Paused 40%");
  });
});

describe("a total that is not real", () => {
  const bad = row({ totalGb: 0.004, downloadedGb: 1.1, progress: 0.99 });
  it("is treated as unknown", () => {
    expect(knownDownloadTotalGb(bad)).toBeNull();
    expect(knownDownloadTotalGb(row({ totalGb: 0 }))).toBeNull();
    expect(knownDownloadTotalGb(row({ totalGb: 5, downloadedGb: 9 }))).toBeNull();
    expect(knownDownloadTotalGb(row({ totalGb: 10.6, downloadedGb: 1 }))).toBe(10.6);
  });
  it("shows no x / 0.0 GB and no percent, only the bytes so far", () => {
    expect(downloadSizeTooltip(bad)).not.toContain("/");
    expect(downloadSizeTooltip(bad)).toContain("1.1");
    expect(downloadProgressLabel(bad)).not.toContain("%");
    expect(downloadProgressPercent(bad)).toBeNull();
  });
});

describe("downloadRate", () => {
  it("knows nothing from one reading or under 3 s of readings", () => {
    expect(downloadRate([{ atMs: 0, downloadedGb: 1 }], 10)).toBeNull();
    expect(downloadRate([{ atMs: 0, downloadedGb: 1 }, { atMs: 2000, downloadedGb: 1.2 }], 10)).toBeNull();
  });

  it("gives MB/s and the seconds left from the last readings", () => {
    const rate = downloadRate([{ atMs: 0, downloadedGb: 1 }, { atMs: 10_000, downloadedGb: 2 }], 11);
    expect(rate?.mbPerSecond).toBeCloseTo(102.4);
    expect(rate?.secondsLeft).toBeCloseTo(90);
  });

  it("has no time left without a total, and no rate when nothing moved", () => {
    expect(downloadRate([{ atMs: 0, downloadedGb: 1 }, { atMs: 5000, downloadedGb: 1.5 }], null)?.secondsLeft).toBeNull();
    expect(downloadRate([{ atMs: 0, downloadedGb: 1 }, { atMs: 5000, downloadedGb: 1 }], 10)).toBeNull();
  });

  it("slows while the size stops changing and shows nothing once the last change is over 20 s old", () => {
    const samples = [{ atMs: 0, downloadedGb: 1 }, { atMs: 10_000, downloadedGb: 2 }];
    expect(downloadRate(samples, 11, 20_000)?.mbPerSecond).toBeCloseTo(51.2);
    expect(downloadRate(samples, 11, 35_000)).toBeNull();
  });
});
