import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/plugin-updater", () => ({ check: vi.fn() }));
vi.mock("@tauri-apps/plugin-process", () => ({ relaunch: vi.fn() }));
vi.mock("@tauri-apps/plugin-dialog", () => ({ message: vi.fn() }));

import type { UpdateState } from "../../updater";
import { UpdateLine } from "../UpdateNotice";

const html = (update: UpdateState) => renderToStaticMarkup(<UpdateLine update={update} />);
const buttons = (page: string) => [...page.matchAll(/<button[^>]*>([^<]*)/g)].map((match) => match[1]);
const failed = (at: "check" | "download" | "install", offline = false): UpdateState => ({ step: "failed", at, offline, version: "0.11.0", current: "0.10.0", raw: "os error 28" });

describe("the update line", () => {
  it("says at the first question that the app restarts, and shows the notes as text", () => {
    const page = html({ step: "offered", version: "0.11.0", current: "0.10.0", notes: ["Faster chat", "<b>x</b>"] });
    expect(page).toContain("Version 0.11.0 is available. You have 0.10.0.");
    expect(page).toContain("The app restarts afterwards to install it.");
    expect(page).toContain("<li>Faster chat</li><li>&lt;b&gt;x&lt;/b&gt;</li>");
    expect(buttons(page)).toEqual(["Skip this version", "Later", "Download"]);
  });

  it("shows the percent of a download, and none before it is known", () => {
    expect(html({ step: "downloading", version: "0.11.0", percent: 34 })).toContain("34%");
    expect(html({ step: "downloading", version: "0.11.0", percent: null })).not.toContain("%");
  });

  it("offers Restart now and Later once it is downloaded", () => {
    expect(buttons(html({ step: "ready", version: "0.11.0", later: false }))).toEqual(["Later", "Restart now"]);
  });

  it("has a sentence of its own for each failure and one for no connection, with the raw text under Details", () => {
    const pages = [failed("check"), failed("download"), failed("install"), failed("download", true)].map(html);
    expect(pages[0]).toContain("The app could not check for updates.");
    expect(pages[1]).toContain("Version 0.11.0 could not be downloaded. You can go on working with version 0.10.0.");
    expect(pages[2]).toContain("Version 0.11.0 could not be installed. You can go on working with version 0.10.0.");
    expect(pages[3]).toContain("No connection to the update server.");
    for (const page of pages) {
      expect(page).toMatch(/<details><summary>Details<\/summary><span class="mono-text">os error 28<\/span><\/details>/);
      expect(buttons(page)).toEqual(["Dismiss", "Try again"]);
    }
  });
});
