import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
vi.mock("@tauri-apps/plugin-updater", () => ({ check: vi.fn() }));
vi.mock("@tauri-apps/plugin-process", () => ({ relaunch: vi.fn() }));
vi.mock("@tauri-apps/plugin-dialog", () => ({ ask: vi.fn(), message: vi.fn() }));

import { UpdatesPanel } from "../UpdatesPanel";

describe("Settings > Updates", () => {
  it("offers Check for updates in the desktop app", () => {
    const html = renderToStaticMarkup(<UpdatesPanel desktop />);
    expect(html).toContain("Updates");
    expect(html).toContain(">Check for updates<");
  });

  it("is absent in a browser, where there is no updater", () => {
    expect(renderToStaticMarkup(<UpdatesPanel desktop={false} />)).toBe("");
  });
});
