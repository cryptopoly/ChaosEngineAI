/**
 * What a playing film redraws on the Timeline (PF-8): the playhead line carries its own position, and the screen's ten
 * renders a second give every block the props it had, so memo leaves the blocks alone. Mounted without a DOM; the
 * translations, the player and the lead's hold are stand-ins.
 */
import { isValidElement, type ReactElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
vi.mock("react-i18next", () => {
  const t = (_key: string, options: { defaultValue?: string } = {}) => options.defaultValue ?? "";
  return { useTranslation: () => ({ t }) };
});
vi.mock("../../lead/LeadHold", async (original) => ({ ...(await original<object>()), useLeadHold: () => null }));
const film = vi.hoisted(() => ({ now: 0 }));
vi.mock("../useMixerRoughCut", () => ({
  useMixerRoughCut: () => ({
    cut: { total: 8, pieces: [], sounds: [], captions: [], brand: null },
    player: { ready: true, playing: true, timeS: film.now, now: () => film.now, seek: vi.fn(), pause: vi.fn(), toggle: vi.fn() },
  }),
}));

import type { StoryboardProject, StoryboardTimeline } from "../../../../types";
import { mountHook } from "../../__tests__/hookRunner";
import { shot, take } from "../../variations/__tests__/fixtures";
import { MixerTab } from "../MixerTab";
import { Timeline, TimelineClip, TimelineLane, type TimelineProps } from "../Timeline";

type El = ReactElement<Record<string, unknown>>;

function all(node: unknown, type: unknown, out: El[] = []): El[] {
  if (Array.isArray(node)) node.forEach((child) => all(child, type, out));
  else if (isValidElement(node)) {
    const el = node as El;
    if (el.type === type) out.push(el);
    all(el.props.children, type, out);
  }
  return out;
}

const names = ["a", "b"];
const project = {
  id: "p", revision: 1, name: "Film", defaults: { width: 1280, height: 720, fps: 24, exportPreset: "16:9" }, audio: [], captions: [], batches: [],
  references: { characters: [], places: [] }, export: { aiLabel: { embedTag: true } }, undoStack: [], redoStack: [],
  shots: names.map((n) => shot([take(`t-${n}`, 1, n, n)], { id: n, title: n })),
} as unknown as StoryboardProject;
const timeline: StoryboardTimeline = {
  total: 8, audio: [], problems: [],
  shots: names.map((id, i) => ({ id, start: i * 4, end: i * 4 + 4, duration: 4, source_in: 0, source_out: 4, transition_type: "cut", transition_seconds: 0, measured: true, ready: true })),
};

afterEach(() => vi.unstubAllGlobals());

describe("the Timeline while the film plays", () => {
  it("ten renders a second hand every block the props it already has", async () => {
    let frame: FrameRequestCallback = () => undefined;
    vi.stubGlobal("requestAnimationFrame", (next: FrameRequestCallback) => ((frame = next), 1));
    vi.stubGlobal("cancelAnimationFrame", () => undefined);
    vi.stubGlobal("document", { addEventListener: vi.fn(), removeEventListener: vi.fn() });
    const story = { busy: false, op: vi.fn(async () => true), opFrom: vi.fn(), undo: vi.fn(), redo: vi.fn(), reload: vi.fn() };
    const render = { job: null, starting: false, error: null, previewVersion: 0, hasPreview: false, needsVideoTools: false, clearError: vi.fn() };
    const props = { story, project, timeline, dataDirectory: null, onOpenShot: vi.fn(), render } as unknown as Parameters<typeof MixerTab>[0];
    const screen = mountHook(() => MixerTab(props) as El);

    const line = () => all(screen.now, Timeline)[0].props as unknown as TimelineProps;
    const blocks = () =>
      all(mountHook(() => Timeline(line()) as El).now, TimelineLane).flatMap((lane) =>
        all(mountHook(() => TimelineLane(lane.props as never) as El).now, TimelineClip).map((el) => el.props));

    const before = blocks();
    expect(before).toHaveLength(4); // two shots, each with its picture and its own sound
    film.now = 2.5;
    frame(0);
    await Promise.resolve();
    expect(line().playheadS).toBe(2.5);
    blocks().forEach((now, i) => {
      for (const name of Object.keys(now)) expect(now[name], `block ${i}: ${name}`).toBe(before[i][name]);
    });
    screen.unmount();
  });

  it("only the playhead line carries the playhead's position", () => {
    const noop = () => undefined;
    const html = renderToStaticMarkup(
      <Timeline projectId="p" durationS={8} pxPerSecond={40} playheadS={2} lanes={[]} laneLabels={{} as TimelineProps["laneLabels"]} selectedId={null}
        selectedType={null} onSelect={noop} onCommit={noop} onRelink={noop} onKeyDown={noop} onAdd={noop} onSeek={noop} onClearSelection={noop} />,
    );
    expect(html).toContain('<div class="timeline__playhead" aria-hidden="true" style="--playhead-x:80">');
    expect(html.match(/--playhead-x/g)).toHaveLength(1);
  });
});
