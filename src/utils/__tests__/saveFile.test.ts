import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const shell = vi.hoisted(() => ({ on: false }));
vi.mock("@tauri-apps/api/core", () => ({ isTauri: () => shell.on }));

import { hearSaved, saveFile, savedFile } from "../saveFile";

describe("saving a file from the page", () => {
  const links: Array<{ href: string; download: string }> = [];
  const revoked = vi.fn();

  beforeEach(() => {
    vi.useFakeTimers();
    links.length = 0;
    revoked.mockClear();
    let made = 0;
    vi.stubGlobal("URL", { createObjectURL: () => `blob:made-${++made}`, revokeObjectURL: revoked });
    vi.stubGlobal("document", {
      createElement: () => {
        const link = { href: "", download: "", click: () => links.push({ href: link.href, download: link.download }), remove: () => undefined };
        return link;
      },
      body: { appendChild: () => undefined },
    });
  });
  afterEach(() => {
    savedFile.dismiss();
    shell.on = false;
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it("names it in a browser, which tells nobody how it went", () => {
    const follow = vi.fn();
    const stop = savedFile.subscribe(follow);
    saveFile(new Blob(["x"]), "trip.md");
    expect(links).toEqual([{ href: "blob:made-1", download: "trip.md" }]);
    expect(savedFile.get()).toEqual({ name: "trip.md", state: "started", path: null });
    expect(follow).toHaveBeenCalledTimes(1);
    vi.advanceTimersByTime(10_000);
    expect(revoked).toHaveBeenCalledWith("blob:made-1");
    stop();
  });

  it("says on the desktop what the shell says: where it is, under the name it got, or that it failed", () => {
    shell.on = true;
    saveFile(new Blob(["x"]), "trip.md");
    saveFile("blob:bundle", "film.chaosfilm");
    expect(savedFile.get()).toBeNull();
    hearSaved({ url: "blob:someone-else", path: "/d/x", success: true });
    expect(savedFile.get()).toBeNull();
    hearSaved({ url: "blob:made-1", path: "C:\\Users\\me\\Downloads\\trip (1).md", success: true });
    expect(savedFile.get()).toEqual({ name: "trip (1).md", state: "saved", path: "C:\\Users\\me\\Downloads\\trip (1).md" });
    hearSaved({ url: "blob:bundle", path: null, success: false });
    expect(savedFile.get()).toEqual({ name: "film.chaosfilm", state: "failed", path: null });
    expect(revoked.mock.calls).toEqual([["blob:made-1"], ["blob:bundle"]]);
  });

  it("says so when the page cannot even begin", () => {
    vi.stubGlobal("URL", { createObjectURL: () => { throw new Error("out of memory"); } });
    saveFile(new Blob(["x"]), "trip.md");
    expect(savedFile.get()).toEqual({ name: "trip.md", state: "failed", path: null });
  });
});
