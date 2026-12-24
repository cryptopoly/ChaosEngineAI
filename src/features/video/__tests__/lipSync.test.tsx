import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import type { LipSyncScoreStatus } from "../../../api";
import type { ComponentProps } from "react";
import { LipSyncAudioPicker } from "../LipSyncAudioPicker";
import { LipSyncScoreNote } from "../LipSyncScoreAddon";
import {
  EMPTY_LIP_SYNC,
  lipSyncClip,
  lipSyncEstimateSeconds,
  lipSyncOfClip,
  lipSyncPayloadFields,
  lipSyncTakeCount,
  type LipSyncBlock,
} from "../lipSyncLogic";

// The 4-bit LTX-2.3 row's measured figures (backend_service/catalog/video_models.py).
const BLOCK: LipSyncBlock = {
  secondsPerShot: 118,
  secondsPerShotWarm: 70,
  estimateRef: { width: 768, height: 512, frames: 121 },
};

describe("lip-sync logic", () => {
  it("defaults to 3 takes for a sung vocal and 1 for speech (D-110)", () => {
    expect(lipSyncTakeCount(null, true)).toBe(3);
    expect(lipSyncTakeCount(null, false)).toBe(1);
    expect(lipSyncTakeCount(4, false)).toBe(4);
    expect(lipSyncTakeCount(9, true)).toBe(4);
  });

  it("follows the backend's 8k+1 and 3 to 8 s rule", () => {
    expect(lipSyncClip(124, 24)).toEqual({ frames: 121, seconds: 5, ok: true });
    expect(lipSyncClip(49, 24).ok).toBe(false);
    expect(lipSyncClip(241, 24).ok).toBe(false);
  });

  it("multiplies the estimate by the takes, as the backend does", () => {
    expect(lipSyncEstimateSeconds(BLOCK, 768, 512, 121, 1)).toBe(118);
    expect(lipSyncEstimateSeconds(BLOCK, 768, 512, 121, 3)).toBe(288);
    expect(lipSyncEstimateSeconds(BLOCK, 768, 512, 121, 3, true)).toBe(240);
    expect(lipSyncEstimateSeconds({ engine: "mlx" }, 768, 512, 121, 3)).toBeNull();
  });
});

describe("lip-sync request fields", () => {
  it("adds the vocal, start, singing and takes only with a vocal on a lip-sync row", () => {
    const sung = { audioPath: "C:/v.wav", start: 2.5, singing: true, takes: 4 };
    expect(lipSyncPayloadFields(true, sung)).toEqual({ audioPath: "C:/v.wav", audioStartSeconds: 2.5, lipSyncSinging: true, lipSyncTakes: 4 });
    expect(lipSyncPayloadFields(true, { ...sung, singing: false, takes: null })).toEqual({ audioPath: "C:/v.wav", audioStartSeconds: 2.5 });
    expect(lipSyncPayloadFields(false, sung)).toEqual({});
    expect(lipSyncPayloadFields(true, EMPTY_LIP_SYNC)).toEqual({});
  });
});

describe("Use settings of a saved clip (VID-07)", () => {
  it("brings the vocal, its start, Sung vocal and the takes back, and nothing for a clip without one", () => {
    const vocal = { audioPath: "/v.wav", audioStartSeconds: 12.5, lipSyncSinging: true, lipSyncTakesAsked: 2 };
    expect(lipSyncOfClip(vocal)).toEqual({ audioPath: "/v.wav", start: 12.5, singing: true, takes: 2 });
    // The default makes three takes of a sung vocal: the form gets the default back, not the three.
    const takes = [1, 2, 3].map((take) => ({ take, artifactId: `t${take}`, seed: take, kept: take === 1 }));
    expect(lipSyncOfClip({ ...vocal, lipSyncTakesAsked: null, lipSyncTakes: takes }).takes).toBeNull();
    // Saved before the settings were kept: the takes are counted, the start is unknown.
    expect(lipSyncOfClip({ audioPath: "/v.wav", audioStartSeconds: null, lipSyncTakes: takes })).toEqual({ audioPath: "/v.wav", start: 0, singing: false, takes: 3 });
    expect(lipSyncOfClip({ audioPath: null })).toEqual(EMPTY_LIP_SYNC);
  });
});

describe("LipSyncAudioPicker", () => {
  const render = (value = EMPTY_LIP_SYNC, numFrames = 121, hasStartImage = true, vocal?: ComponentProps<typeof LipSyncAudioPicker>["vocal"]) =>
    renderToStaticMarkup(
      <LipSyncAudioPicker block={BLOCK} value={value} onChange={() => undefined} numFrames={numFrames} fps={24}
        width={768} height={512} hasStartImage={hasStartImage} vocal={vocal} />,
    );

  it("offers a vocal file and nothing else until one is chosen", () => {
    const html = render();
    expect(html).toContain("Vocal for lip sync");
    expect(html).toContain("3 to 8 s");
    expect(html).not.toContain("Takes");
  });

  it("shows the start, the singing switch, the takes and the estimate for a sung vocal", () => {
    const html = render({ audioPath: "C:/v/vocals.wav", start: 1.2, singing: true, takes: null });
    expect(html).toContain("vocals.wav");
    expect(html).toContain("Sung vocal");
    expect(html).toContain("Default (3)");
    expect(html).toContain("4 (best quality)");
    expect(html).toContain("About 5 min for 3 takes of a 5.0 s clip");
  });

  it("says how long the vocal is, and at the field that a start is past its end (VID-08)", () => {
    const from = (start: number, vocal: ComponentProps<typeof LipSyncAudioPicker>["vocal"]) =>
      render({ audioPath: "/v/vocals.wav", start, singing: false, takes: null }, 121, true, vocal);
    const inside = from(12, { facts: 30, problem: null });
    expect(inside).toContain("of 30.0 s");
    expect(inside).not.toContain("aria-invalid");
    const past = from(30, { facts: 30, problem: null });
    expect(past).toContain("aria-invalid");
    expect(past).toContain("The vocal is only 30.0 s long");
    expect(from(99, { facts: null, problem: null })).not.toContain("aria-invalid"); // the length is not known here
    expect(from(0, { facts: null, problem: "Lip sync takes a WAV or FLAC file" })).toContain("Lip sync takes a WAV or FLAC file");
  });

  it("warns about a clip outside 3 to 8 s and a missing start image", () => {
    const html = render({ audioPath: "v.wav", start: 0, singing: false, takes: 1 }, 241, false);
    expect(html).toContain("lip sync needs 3 to 8 s");
    expect(html).toContain("add one above");
  });
});

describe("LipSyncScoreNote (D-132)", () => {
  const status = (patch: Partial<LipSyncScoreStatus> = {}, job: Partial<LipSyncScoreStatus["job"]> = {}): LipSyncScoreStatus => ({
    installed: false, packagesInstalled: false, modelInstalled: false, folder: "~/.chaosengine/addons/lipsync-score",
    downloadMb: 90, diskMb: 0, packages: [], faceModelUrl: "https://example.invalid/face.task",
    job: { phase: "idle", error: null, running: false, done: false, startedAt: 0, finishedAt: 0, ...job },
    ...patch,
  });
  const render = (value: LipSyncScoreStatus | null) =>
    renderToStaticMarkup(<LipSyncScoreNote status={value} takes={3} onInstall={() => undefined} />);

  it("says plainly that takes are not scored and offers the install with its size", () => {
    const html = render(status());
    expect(html).toContain("Takes are not scored");
    expect(html).toContain("take 1 is used");
    expect(html).toContain("Install sync scoring (about 90 MB)");
  });

  it("shows the install step while it runs and the reason when it failed", () => {
    expect(render(status({}, { phase: "model", running: true }))).toContain("Downloading the face model");
    const failed = render(status({}, { phase: "error", error: "pip said no", done: true }));
    expect(failed).toContain("Install failed: pip said no");
    expect(failed).toContain("Install sync scoring");
  });

  it("shows why the install could not start, with the install button still offered", () => {
    const html = renderToStaticMarkup(
      <LipSyncScoreNote status={status()} takes={3} onInstall={() => undefined} installError="backend refused" />,
    );
    expect(html).toContain("Install failed: backend refused");
    expect(html).toContain("Install sync scoring");
  });

  it("says the best take is kept once installed, and nothing before the status arrives", () => {
    expect(render(status({ installed: true }))).toContain("the best of the 3 takes is kept");
    expect(render(null)).toBe("");
  });
});
