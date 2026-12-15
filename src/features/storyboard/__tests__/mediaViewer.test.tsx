import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { StoryboardShot, StoryboardTake } from "../../../types";
import { MediaViewer, shotViewerItems, viewerStep, type ViewerItem } from "../MediaViewer";
import shotCard from "../ShotCard.tsx?raw";
import takesStrip from "../TakesStrip.tsx?raw";
import candidateTiles from "../flow/style/FlowParts.tsx?raw";
import boardTab from "../board/BoardTab.tsx?raw";
import boardCard from "../board/BoardCard.tsx?raw";

const noop = () => undefined;
const items: ViewerItem[] = [
  { rel: "media/s1/t1/still.png", kind: "still", label: "Shot 1 · Take 1" },
  { rel: "media/s1/t2/clip.mp4", kind: "clip", label: "Shot 1 · Take 2" },
  { rel: "media/s1/t3/still.png", kind: "still", label: "Shot 1 · Take 3" },
];
const view = (list: ViewerItem[], start = 0) => renderToStaticMarkup(<MediaViewer projectId="p" items={list} start={start} onClose={noop} />);

// A viewer that steps through several shots (the Board, the Overview's sheet) acts on the shot of the item on screen.
describe("a viewer of several shots' takes", () => {
  const several: ViewerItem[] = [
    { rel: "media/s1/t1/still.png", kind: "still", label: "Shot 1", shotId: "s1", takeId: "t1", hasStill: true },
    { rel: "media/refs/c1.png", kind: "still", label: "Mara" },
  ];
  const actionsOf = (item: ViewerItem) => (item.shotId ? { activeTake: "t1", onMorePictures: noop } : undefined);

  it("gives the item on screen its own shot's footer, and none to a picture that is not a take", () => {
    const first = renderToStaticMarkup(<MediaViewer projectId="p" items={several} start={0} onClose={noop} takeActions={actionsOf} />);
    expect(first).toContain(">In the film</span>");
    expect(first).toContain(">More pictures</button>");
    const cast = renderToStaticMarkup(<MediaViewer projectId="p" items={several} start={1} onClose={noop} takeActions={actionsOf} />);
    expect(cast).not.toContain("media-viewer__footer");
  });
});

// B1465: a picture or clip in a project could not be looked at large.
describe("the project media viewer", () => {
  it("is a modal dialog named after what it shows, with its place among several", () => {
    const html = view(items, 1);
    expect(html).toContain('role="dialog"');
    expect(html).toContain('aria-modal="true"');
    expect(html).toContain("Shot 1 · Take 2");
    expect(html).toContain("2 of 3");
    expect(html).toContain('data-kind="clip"');
    expect(html).toContain('aria-label="Previous"');
    expect(html).toContain('aria-label="Next"');
    expect(html).toContain('aria-label="Close"');
  });

  it("has no previous or next for a single picture", () => {
    const html = view(items.slice(0, 1));
    expect(html).toContain('data-kind="still"');
    expect(html).not.toContain('aria-label="Next"');
    expect(html).not.toContain("1 of 1");
  });

  it("steps with the arrow keys, Home and End, and stays at the ends", () => {
    expect(viewerStep(0, 3, "ArrowRight")).toBe(1);
    expect(viewerStep(2, 3, "ArrowRight")).toBe(2);
    expect(viewerStep(1, 3, "ArrowLeft")).toBe(0);
    expect(viewerStep(0, 3, "ArrowLeft")).toBe(0);
    expect(viewerStep(1, 3, "Home")).toBe(0);
    expect(viewerStep(1, 3, "End")).toBe(2);
    expect(viewerStep(1, 3, "a")).toBeNull();
    expect(viewerStep(0, 1, "ArrowRight")).toBeNull();
  });

  it("lists a shot's takes, the clip when a take has one, and starts on the take asked for", () => {
    const take = (id: string, still: string | null, clip: string | null) =>
      ({ id, still, clip, hashes: { still: still ? "h" : null, clip: clip ? "c" : null } }) as unknown as StoryboardTake;
    const shot = { id: "s1", activeTake: "t2", takes: [take("t1", "a.png", null), take("t2", "b.png", "b.mp4"), take("t3", null, null)] } as unknown as StoryboardShot;
    const all = shotViewerItems(shot, (n) => `Take ${n}`);
    expect(all.items.map((item) => [item.rel, item.kind, item.label])).toEqual([["a.png", "still", "Take 1"], ["b.mp4", "clip", "Take 2"]]);
    expect(all.start).toBe(1);
    expect(shotViewerItems(shot, (n) => `Take ${n}`, "t1").start).toBe(0);
    expect(shotViewerItems(shot, (n) => `Take ${n}`, "t2", "still").items[1]).toMatchObject({ rel: "b.png", kind: "still" });
  });

  it("opens from the shot card's picture, a take, a cast picture and a board card without taking over their own clicks and keys", () => {
    // the shot card: its own button over the picture; Enter on it must not also open the shot editor
    // the whole picture or poster opens large, for a clip too (D0230): no corner-only button
    expect(shotCard).toContain('className="shot-card__open"');
    expect(shotCard).not.toContain("shot-card__open--corner");
    expect(shotCard).toContain("onClick={() => setPlaying(true)}"); // Play in the middle of a clip is unchanged
    expect(shotCard).toContain("onKeyDown={(event) => event.stopPropagation()}");
    // a take: a click still picks another take; on the take in use it opens it large
    expect(takesStrip).toContain("if (!active) onPick(take.id);\n              else onOpen?.(take.id);");
    // a style or cast picture: its own Open large button beside the tile that picks it
    expect(candidateTiles).toContain('className="flow-tile__open"');
    expect(candidateTiles).toContain("<MediaViewer");
    // the board: a double click, and a toolbar button for the keyboard; dragging and selecting are the board's own
    expect(boardCard).toContain("onDoubleClick={() => onOpen?.(card.id)}");
    expect(boardTab).toContain("<MediaViewer");
  });
});
