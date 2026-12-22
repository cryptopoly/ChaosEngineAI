import { afterEach, describe, expect, it, vi } from "vitest";

const invoke = vi.fn();
vi.mock("@tauri-apps/api/core", () => ({ invoke: (...args: unknown[]) => invoke(...args), isTauri: vi.fn(() => true) }));

import {
  attachAccept,
  CHAT_DOCUMENT_EXTENSIONS,
  PICTURE_TYPE_BY_EXTENSION,
  refusalText,
  sortAttachments,
} from "../chatAttachments";
import { readDroppedFiles } from "../useDesktopFileDrop";
import { CHAT_IMAGE_TYPES } from "../../../utils/chatImageTypes";

declare const require: (id: string) => unknown;
const { readFileSync } = require("node:fs") as { readFileSync: (p: URL, enc: string) => string };
const source = (path: string) => readFileSync(new URL(`../../../../${path}`, import.meta.url), "utf8");
const quoted = (text: string) => [...text.matchAll(/"\.?([a-z]+)"/g)].map((match) => match[1]).sort();

const file = (name: string, type = "", size = 10) => {
  const made = new File(["x"], name, { type });
  Object.defineProperty(made, "size", { value: size });
  return made;
};
// The English text with its values filled in, as the page shows it.
const t = ((_key: string, options: Record<string, unknown>) =>
  String(options.defaultValue).replace(/\{(\w+)\}/g, (_all, name: string) => String(options[name]))) as never;

describe("what the chat takes (SC-4)", () => {
  it("holds the same types as the backend and the desktop shell", () => {
    const documents = [...CHAT_DOCUMENT_EXTENSIONS].sort();
    const backend = source("backend_service/app.py").match(/DOC_ALLOWED_EXTENSIONS = \{([^}]*)\}/)![1];
    const shell = source("src-tauri/src/dropped_files.rs");
    expect(quoted(backend)).toEqual(documents);
    expect(quoted(shell.match(/DOCUMENT_EXTENSIONS: &\[&str\] = &\[([^\]]*)\]/)![1])).toEqual(documents);
    expect(quoted(shell.match(/PICTURE_EXTENSIONS: &\[&str\] = &\[([^\]]*)\]/)![1])).toEqual(Object.keys(PICTURE_TYPE_BY_EXTENSION).sort());
    expect(new Set(Object.values(PICTURE_TYPE_BY_EXTENSION))).toEqual(new Set(CHAT_IMAGE_TYPES));
  });

  it("offers documents to every model and pictures only to one that sees them", () => {
    expect(attachAccept(true)).toContain("image/png");
    expect(attachAccept(true)).toContain(".pdf");
    expect(attachAccept(false)).not.toContain("image/");
    expect(attachAccept(false)).toContain(".pdf");
    expect(attachAccept(true)).not.toContain(".mp3");
  });

  it("keeps what it can take and says why it leaves the rest, naming each file", () => {
    const picked = [file("Notes.PDF"), file("photo.png", "image/png"), file("song.mp3", "audio/mpeg"), file("README"), file("huge.txt", "text/plain", 51 * 1024 * 1024)];
    const { usable, refused } = sortAttachments(picked, false);
    expect(usable.map((item) => item.name)).toEqual(["Notes.PDF"]);
    expect(refused.map((item) => item.reason)).toEqual(["noVision", "unsupported", "unsupported", "tooLarge"]);
    const text = refusalText(refused, t);
    for (const name of ["photo.png", "song.mp3", "README", "huge.txt"]) expect(text).toContain(name);
    expect(sortAttachments(picked, true).usable.map((item) => item.name)).toEqual(["Notes.PDF", "photo.png"]);
    expect(sortAttachments([file("photo.png", "image/png", 11 * 1024 * 1024), file("a.svg", "image/svg+xml")], true).refused.map((item) => item.reason))
      .toEqual(["tooLarge", "unsupported"]);
  });
});

describe("files dropped on the desktop window (SC-4)", () => {
  afterEach(() => invoke.mockReset());

  it("reads each one through the shell and gives a picture its type", async () => {
    invoke.mockResolvedValue(new TextEncoder().encode("hello").buffer);
    const { files, refused } = await readDroppedFiles(["C:\\Users\\me\\Notes.md", "/home/me/photo.JPG"], true);
    expect(refused).toEqual([]);
    expect(files.map((item) => [item.name, item.type])).toEqual([["Notes.md", ""], ["photo.JPG", "image/jpeg"]]);
    expect(await files[0].text()).toBe("hello");
    expect(invoke.mock.calls).toEqual([
      ["read_dropped_file", { path: "C:\\Users\\me\\Notes.md" }],
      ["read_dropped_file", { path: "/home/me/photo.JPG" }],
    ]);
  });

  it("never asks the shell for a file the chat cannot take, and turns the shell's refusals into reasons", async () => {
    invoke.mockImplementation((_command: string, { path }: { path: string }) =>
      Promise.reject({ "/a/folder.txt": "notAFile", "/a/big.pdf": "tooLarge", "/a/gone.md": "unreadable", "/a/swapped.md": "changed" }[path]));
    const { files, refused } = await readDroppedFiles(
      ["/a/movie.mp4", "/a/photo.png", "/a/folder.txt", "/a/big.pdf", "/a/gone.md", "/a/swapped.md"], false);
    expect(files).toEqual([]);
    expect(refused).toEqual([
      { name: "movie.mp4", reason: "unsupported" },
      { name: "photo.png", reason: "noVision" },
      { name: "folder.txt", reason: "unsupported" },
      { name: "big.pdf", reason: "tooLarge" },
      { name: "gone.md", reason: "unreadable" },
      { name: "swapped.md", reason: "unreadable" },
    ]);
    expect(invoke).toHaveBeenCalledTimes(4);
  });
});
