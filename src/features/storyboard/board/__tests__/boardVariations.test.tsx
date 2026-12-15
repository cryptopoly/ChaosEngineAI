import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { StoryboardProject, StoryboardShot } from "../../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

// The Variations panel is its own work package: stand-ins show what the Board hands it.
vi.mock("../../variations", async () => {
  const { createElement } = await import("react");
  return {
    ShotVariations: (props: { shot: StoryboardShot; number: number; compact?: boolean; quality?: unknown; target?: unknown; onClose?: () => void }) =>
      createElement("section", {
        "data-variations": props.shot.id,
        "data-number": props.number,
        "data-compact": String(Boolean(props.compact)),
        "data-quality": JSON.stringify(props.quality ?? null),
        "data-target": JSON.stringify(props.target ?? null),
      }),
    VariationsButton: () => null,
    MoreVariationsDialog: () => null,
    takeGroups: () => [],
  };
});

import { LeadHoldProvider } from "../../lead/LeadHold";
import type { UseStoryboardResult } from "../../useStoryboard";
import { BoardCard } from "../BoardCard";
import { boardCards } from "../boardLogic";
import { BoardSide } from "../BoardSide";
import { BoardToolbar } from "../BoardToolbar";

const noop = () => undefined;
// eslint-disable-next-line @typescript-eslint/no-explicit-any
declare function require(id: string): any;

function take(id: string) {
  return { id, still: `media/${id}.png`, clip: null, hashes: { still: id }, settings: {}, measuredSeconds: null, createdAt: 0, origin: "batch", basis: null };
}

function shot(id: string, title: string, takes = 0): StoryboardShot {
  const list = Array.from({ length: takes }, (_, i) => take(`${id}t${i + 1}`));
  return {
    id, order: 0, title, status: "done", stillPrompt: "", motionPrompt: "", referenceImages: [], startFrom: "generate",
    endImage: null, seconds: 4, seed: null, locked: false, trimIn: 0, trimOut: null, speed: 1, takes: list,
    activeTake: list[0]?.id ?? null, transition: { type: "cut", seconds: 0 }, nativeSoundDb: 0, redo: false,
  } as unknown as StoryboardShot;
}

const project = {
  id: "p1", name: "Film", revision: 2, shots: [shot("s1", "Dawn", 1), shot("s2", "Lamp", 3)], audio: [], captions: [], batches: [],
  references: { characters: [{ id: "c1", name: "Mara", description: "", images: [] }], places: [], styles: [] },
  defaults: { exportPreset: "16:9", width: 1280, height: 720, fps: 24 },
} as unknown as StoryboardProject;

const story = {
  projectId: "p1", project, busy: false, batch: null, op: vi.fn(), startBatch: vi.fn(), cancelBatch: vi.fn(),
  guide: { quality: { target: { width: 1280, height: 720, fps: 24 }, takes: { s2: { s2t1: { pass: "final" } } } } },
} as unknown as UseStoryboardResult;

function card(id: string) {
  const model = boardCards(project).find((c) => c.id === id)!;
  return renderToStaticMarkup(
    <BoardCard projectId="p1" card={model} pos={{ x: 0, y: 0 }} selected={false} current dragging={false} onPointerDown={noop} onKeyDown={noop} onFocus={noop} />,
  );
}

function side(selected: string[]) {
  return renderToStaticMarkup(<BoardSide story={story} project={project} selected={selected} chat={{}} onTab={noop} onClearSelection={noop} />);
}

describe("Board: shot variations", () => {
  it("marks a card with more than one take with a stack and the count, and says it in the card's name", () => {
    const many = card("s2");
    expect(many).toContain('aria-label="Shot 2 · Lamp · 3 takes"');
    expect(many).toMatch(/class="board-card__takes" aria-hidden="true" title="3 takes"><svg[^>]*>.*<\/svg>3<\/span>/);
    const one = card("s1");
    expect(one).toContain('aria-label="Shot 1 · Dawn"');
    expect(one).not.toContain("board-card__takes");
    expect(card("c1")).not.toContain("board-card__takes");
  });

  it("shows the selected shot's variations, compact, above its chat; nothing for a reference or no selection", () => {
    const html = side(["s2"]);
    expect(html).toContain('data-variations="s2"');
    expect(html).toContain('data-number="2"');
    expect(html).toContain('data-compact="true"');
    // The panel gets the shot's take quality and the film's size from the project's guide.
    expect(html).toContain("s2t1");
    expect(html).toContain("1280");
    expect(html.indexOf("data-variations")).toBeLessThan(html.indexOf("board-card-chat"));
    expect(side([])).not.toContain("data-variations");
    expect(side(["c1"])).not.toContain("data-variations");
    expect(side(["s1", "s2"])).not.toContain("data-variations");
  });

  describe("toolbar", () => {
    const base = { zoom: 1, multi: false, selectedCount: 0, selectedShots: 0, canOrder: true, busy: false, onZoomIn: noop, onZoomOut: noop, onFit: noop, onMulti: noop, onClear: noop, onOrder: noop, onAddFiles: noop };

    it("offers Variations for one shot, and More pictures… and More clips… for several", () => {
      const one = renderToStaticMarkup(<BoardToolbar {...base} selectedCount={1} selectedShots={1} onVariations={noop} />);
      expect(one).toMatch(/<button type="button" class="secondary-button">Variations<\/button>/);
      expect(one).not.toContain("More pictures");
      const several = renderToStaticMarkup(<BoardToolbar {...base} selectedCount={3} selectedShots={3} onMorePictures={noop} onMoreClips={noop} />);
      expect(several).not.toContain(">Variations<");
      expect(several).toMatch(/<button type="button" class="secondary-button">More pictures…<\/button>/);
      expect(several).toMatch(/<button type="button" class="secondary-button">More clips…<\/button>/);
      expect(renderToStaticMarkup(<BoardToolbar {...base} />)).not.toContain("Variations");
    });

    it("says where the selected shot's takes are while the side column sits below the board (a narrow screen)", () => {
      const one = renderToStaticMarkup(<BoardToolbar {...base} selectedCount={1} selectedShots={1} onVariations={noop} />);
      expect(one).toContain('<span class="muted-text board-toolbar__takes-hint">Variations shows this shot&#x27;s takes.</span>');
      expect(renderToStaticMarkup(<BoardToolbar {...base} selectedCount={2} selectedShots={2} onMorePictures={noop} />)).not.toContain("board-toolbar__takes-hint");
      // Shown only where the side column is not beside the board.
      const { readFileSync } = require("node:fs") as { readFileSync: (p: URL, enc: string) => string };
      const boardCss = readFileSync(new URL("../board.css", import.meta.url), "utf8");
      expect(boardCss).toMatch(/\.board-toolbar__takes-hint \{\s*display: none;/);
      expect(boardCss).toMatch(/@media \(max-width: 1099px\) \{\s*\.board-toolbar__takes-hint \{\s*display: inline;/);
    });

    it("turns More pictures… and More clips… off with the reason while the lead holds the project; Variations stays", () => {
      const held = renderToStaticMarkup(
        <LeadHoldProvider value="The lead is making clip 2 of 4.">
          <BoardToolbar {...base} selectedCount={2} selectedShots={2} onMorePictures={noop} onMoreClips={noop} />
          <BoardToolbar {...base} selectedCount={1} selectedShots={1} onVariations={noop} />
        </LeadHoldProvider>,
      );
      expect(held).toMatch(/disabled="" title="The lead is making clip 2 of 4\.">More pictures…/);
      expect(held).toMatch(/disabled="" title="The lead is making clip 2 of 4\.">More clips…/);
      expect(held).toMatch(/<button type="button" class="secondary-button">Variations<\/button>/);
    });
  });
});
