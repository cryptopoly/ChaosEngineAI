import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { MusicLibraryItem } from "../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

// Both cards keep their extra actions in a menu that only exists once opened, so the tests read the props
// the screens hand to the shared card and result area instead of the closed markup.
const seen: { area?: Record<string, any>; cards: Array<Record<string, any>> } = { cards: [] };
vi.mock("../../../components/studio/StudioResultArea", () => ({
  StudioResultArea: (props: Record<string, any>) => {
    seen.area = props;
    return null;
  },
}));
vi.mock("../../../components/MediaLibraryCard", async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  MediaLibraryCard: (props: Record<string, any>) => {
    seen.cards.push(props);
    return null;
  },
}));

import { MusicSaveFields } from "../MusicSaveFields";
import { MusicStudioResult } from "../MusicStudioResult";
import { MusicLibraryTab } from "../MusicLibraryTab";
import { buildPayload, defaultForm, formFromItem, itemRevealPath } from "../musicLogic";
import { buildSoundPayload, defaultSoundForm } from "../soundsLogic";
import type { UseMusicState } from "../../../hooks/useMusicState";
import type { UseSendToStoryboard } from "../../storyboard/useSendToStoryboard";

const noop = () => undefined;
const asyncNoop = async () => undefined;

function item(over: Partial<MusicLibraryItem> = {}): MusicLibraryItem {
  return {
    id: "1700000000_aaaaaaaa", kind: "track", title: "Night Drive", caption: "synth", lyrics: "", tags: [],
    createdAt: 1_700_000_000, updatedAt: 1_700_000_000, audio: ".flac", durationS: 30, seed: 1, ...over,
  };
}

describe("title in the request", () => {
  it("sends a trimmed title and leaves a blank one out, for songs and sounds", () => {
    const form = { ...defaultForm(), caption: "piano", mode: "instrumental" as const };
    expect(buildPayload({ ...form, title: "  Night Drive " }, "m").title).toBe("Night Drive");
    expect("title" in buildPayload({ ...form, title: "   " }, "m")).toBe(false);
    const sound = { ...defaultSoundForm(), caption: "door" };
    expect(buildSoundPayload({ ...sound, title: " Creak " }, "m").title).toBe("Creak");
    expect("title" in buildSoundPayload(sound, "m")).toBe(false);
  });

  it("starts a remake without the old title", () => {
    expect(formFromItem(item()).title).toBe("");
  });
});

describe("itemRevealPath", () => {
  it("prefers the copy in the chosen folder, else the Library file", () => {
    expect(itemRevealPath("/lib", item({ exportPath: "/Users/x/Music/Night Drive.flac" }))).toBe("/Users/x/Music/Night Drive.flac");
    expect(itemRevealPath("/lib", item())).toBe("/lib/1700000000_aaaaaaaa.flac");
    expect(itemRevealPath(null, item())).toBeUndefined();
  });
});

describe("MusicSaveFields", () => {
  const render = (folder: string | undefined, picker = true) =>
    renderToStaticMarkup(
      <MusicSaveFields title="Night Drive" onTitle={noop} folder={folder} onFolder={noop} onPickFolder={picker ? async () => null : undefined} />,
    );

  it("shows the title and the default folder as text, with Change… and no Use the default", () => {
    const html = render("");
    expect(html).toContain("Title (optional)");
    expect(html).toContain('value="Night Drive"');
    expect(html).toContain(">Music and Audio Library only</span>");
    expect(html).toContain(">Change…</button>");
    expect(html).not.toContain("Use the default");
    expect(html).not.toContain("mono-text");
  });

  it("shows the chosen folder and the copy note", () => {
    const html = render("/Users/x/Songs");
    expect(html).toContain(">/Users/x/Songs</span>");
    expect(html).toContain("A copy named after the title is saved in this folder too.");
    expect(html).toMatch(/<button type="button" class="secondary-button">Use the default/);
  });

  it("hides the folder row where there is no folder picker", () => {
    expect(render("", false)).not.toContain("Save to");
  });
});

describe("Reveal File", () => {
  const storyboard = { projects: [], loaded: true, busy: false, enabled: false, notice: null, loadProjects: asyncNoop, send: asyncNoop, dismissNotice: noop } as unknown as UseSendToStoryboard;
  const result = { item: item({ exportPath: "/Users/x/Songs/Night Drive.flac" }), jobSeconds: 5, seed: 1 };
  const area = (onRevealPath?: (path: string) => void) => {
    renderToStaticMarkup(
      <MusicStudioResult kind="track" results={[result]} running={false} libraryDir="/lib" storyboard={storyboard} onRevealPath={onRevealPath}
        emptyText="" onAgain={noop} onVary={noop} onOpenLibrary={noop} />,
    );
    return seen.area as { actions: Array<{ id: string; label: string; onSelect: () => void }> };
  };

  it("is on a finished track in the Studio and reveals the copy in the chosen folder", () => {
    const reveal = vi.fn();
    const action = area(reveal).actions.find((entry) => entry.id === "reveal");
    expect(action?.label).toBe("Reveal file");
    action?.onSelect();
    expect(reveal).toHaveBeenCalledWith("/Users/x/Songs/Night Drive.flac");
    expect(area().actions.some((entry) => entry.id === "reveal")).toBe(false);
  });

  it("is on a Library card too, for the Library file when there is no copy", () => {
    const music = {
      runtime: { libraryDir: "/lib", settings: { idleUnloadMinutes: 10 } },
      library: { items: [item()], unsaved: [], diskBytes: 1, loaded: true, refreshLibrary: asyncNoop, renameItem: asyncNoop, setTags: asyncNoop, deleteItems: async () => [] },
      studio: {}, makeAnotherLike: noop,
    } as unknown as UseMusicState;
    const reveal = vi.fn();
    seen.cards = [];
    renderToStaticMarkup(<MusicLibraryTab music={music} backendOnline onTabChange={noop} onRevealPath={reveal} />);
    const entry = (seen.cards[0].buttons as Array<{ id: string; label: string; onClick: () => void }>).find((button) => button.id === "reveal");
    expect(entry?.label).toBe("Reveal file");
    entry?.onClick();
    expect(reveal).toHaveBeenCalledWith("/lib/1700000000_aaaaaaaa.flac");
    seen.cards = [];
    renderToStaticMarkup(<MusicLibraryTab music={music} backendOnline onTabChange={noop} />);
    expect((seen.cards[0].buttons as Array<{ id: string }>).some((button) => button.id === "reveal")).toBe(false);
  });
});
