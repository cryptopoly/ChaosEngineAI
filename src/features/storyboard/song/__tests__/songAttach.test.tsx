import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
vi.mock("../../../../api/music", () => ({ getMusicLibrary: vi.fn(async () => ({ items: [] })) }));

import { SongAttach } from "../SongAttach";

describe("SongAttach (B1585)", () => {
  it("has a lyrics box beside the file path, so a song attached by path takes its words", () => {
    const html = renderToStaticMarkup(<SongAttach disabled={false} onLibrary={vi.fn()} onFile={vi.fn()} />);
    expect(html).toContain("Or an audio file");
    expect(html).toContain('for="song-attach-lyrics"');
    expect(html).toContain("Lyrics (optional)");
    expect(html).toMatch(/<textarea[^>]*id="song-attach-lyrics"/);
  });
});
