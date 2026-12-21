import { describe, expect, it } from "vitest";
import type { StoryboardProject, StoryboardTimeline } from "../../../types";
import { filmLength, lengthsDiffer, lengthWords, shotMadeSeconds } from "../filmLength";

const t = ((_key: string, o: { defaultValue: string } & Record<string, unknown>) =>
  o.defaultValue.replace(/\{(\w+)\}/g, (_m, k: string) => String(o[k]))) as never;
const project = { shots: [{ seconds: 2 }, { seconds: 2 }, { seconds: 2 }, { seconds: 2 }] } as unknown as Pick<StoryboardProject, "shots">;
const span = (id: string, duration: number, measured: boolean) => ({ id, duration, measured }) as StoryboardTimeline["shots"][number];

describe("film length from one place (STUDIO-5)", () => {
  it("says both numbers only when the made clips differ from the plan", () => {
    const made = { total: 6.8, shots: [span("a", 1.7, true)], audio: [], problems: [] } as StoryboardTimeline;
    expect(filmLength(project, made)).toEqual({ planned: 8, made: 6.8 });
    expect(lengthWords(t, filmLength(project, made))).toBe("8 s planned, 6.8 s made");
    const unmade = { total: 8, shots: [span("a", 2, false)], audio: [], problems: [] } as StoryboardTimeline;
    expect(lengthsDiffer(filmLength(project, unmade))).toBe(false);
    expect(lengthWords(t, filmLength(project, unmade))).toBe("8 s");
    expect(shotMadeSeconds(made, "a", 2)).toBe(1.7);
    expect(shotMadeSeconds(made, "a", 1.7)).toBeNull();
    expect(shotMadeSeconds(unmade, "a", 1)).toBeNull();
  });
});
