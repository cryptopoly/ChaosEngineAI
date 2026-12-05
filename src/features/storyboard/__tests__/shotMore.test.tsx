import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { StoryboardProject } from "../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { ShotMoreFields } from "../ShotMoreFields";
import { shotMoreChanged, shotMoreDefaults, shotMoreReset } from "../shotMoreLogic";
import type { ShotDraft } from "../storyboardLogic";

const noSong = { song: null } as unknown as StoryboardProject;
const withSong = { song: { path: "media/song.wav" } } as unknown as StoryboardProject;

function draft(extra: Partial<ShotDraft> = {}): ShotDraft {
  return {
    stillPrompt: "A harbour at dawn", motionPrompt: "", startFrom: "generate", seconds: "4", seed: "", trimIn: "0", trimOut: "",
    speed: "1", nativeSoundDb: "0", referenceImages: [], leftOut: [], ...extra,
  };
}

describe("the shot editor's More group: rules (D0178)", () => {
  it("knows a new shot's values, muted under a song", () => {
    expect(shotMoreDefaults(noSong)).toEqual({ seed: "", nativeSoundDb: "0", trimIn: "0", trimOut: "", speed: "1" });
    expect(shotMoreDefaults(withSong).nativeSoundDb).toBe("-60");
  });

  it("counts what differs, reading numbers as numbers", () => {
    const defaults = shotMoreDefaults(noSong);
    expect(shotMoreChanged(draft(), defaults)).toBe(0);
    expect(shotMoreChanged(draft({ speed: "1.0", trimIn: "" }), defaults)).toBe(1); // "1.0" is 1; an empty trim in is not 0
    expect(shotMoreChanged(draft({ seed: "7", trimOut: "3.5", nativeSoundDb: "-6" }), defaults)).toBe(3);
    expect(shotMoreChanged(draft(), shotMoreDefaults(withSong))).toBe(1);
  });

  it("Reset puts back only the group's values", () => {
    const changed = draft({ seed: "7", speed: "2", trimIn: "1", trimOut: "3", nativeSoundDb: "-6", stillPrompt: "Kept" });
    const reset = shotMoreReset(changed, shotMoreDefaults(noSong));
    expect(reset).toEqual(draft({ stillPrompt: "Kept" }));
  });
});

describe("the shot editor's More group: what it shows", () => {
  it("starts closed, with a summary of what is set, and keeps every field inside", () => {
    const html = renderToStaticMarkup(<ShotMoreFields project={noSong} draft={draft()} onChange={() => undefined} />);
    expect(html).toMatch(/<details class="disclosure" id="disclosure-shot-more">/);
    expect(html).toContain(">More<");
    expect(html).toContain("Random seed · Sound 0 dB");
    for (const label of ["Seed", "Shot sound level (dB)", "Trim in (s)", "Trim out (s)", "Speed"]) expect(html).toContain(`>${label}<`);
    expect(html).not.toContain("changed");
    expect(html).not.toContain(">Reset<");
  });

  it("says what changed and offers Reset", () => {
    const html = renderToStaticMarkup(
      <ShotMoreFields project={noSong} draft={draft({ seed: "42", trimIn: "0.5", trimOut: "3", speed: "2" })} onChange={() => undefined} />,
    );
    expect(html).toContain("Seed 42 · Sound 0 dB · Trim 0.5 to 3 s · Speed 2×");
    expect(html).toContain("4 changed");
    expect(html).toContain(">Reset<");
  });

  it("under a song: the clip sound switch, and the summary says it is muted", () => {
    const html = renderToStaticMarkup(<ShotMoreFields project={withSong} draft={draft({ nativeSoundDb: "-60" })} onChange={() => undefined} />);
    expect(html).toContain("Clip sound muted");
    expect(html).toContain('role="switch"');
    expect(html).not.toContain("changed");
  });
});
