import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
vi.mock("@tauri-apps/plugin-updater", () => ({ check: vi.fn() }));
vi.mock("@tauri-apps/plugin-process", () => ({ relaunch: vi.fn() }));
vi.mock("@tauri-apps/plugin-dialog", () => ({ ask: vi.fn(), message: vi.fn() }));

import { AboutPanel } from "../AboutPanel";
import { UpdatesRow } from "../UpdatesPanel";

describe("Settings > About", () => {
  it("offers Check for updates in the desktop app", () => {
    const html = renderToStaticMarkup(<UpdatesRow desktop />);
    expect(html).toContain("Updates");
    expect(html).toContain(">Check for updates<");
  });

  it("is absent in a browser, where there is no updater", () => {
    expect(renderToStaticMarkup(<UpdatesRow desktop={false} />)).toBe("");
  });

  it("puts the version, updates, help and the terms in one card", () => {
    const html = renderToStaticMarkup(<AboutPanel appVersion="1.2.3" terms={{}} onReadTerms={() => {}} onOpenExternalUrl={() => {}} desktop />);
    expect(html).toMatch(/href="https:\/\/github\.com\/[^"]+\/docs\/index\.md"[^>]*>Guide</);
    expect(html).toMatch(/href="https:\/\/github\.com\/[^"]+\/releases\/latest"[^>]*>What is new</);
    expect(html).toMatch(/href="https:\/\/github\.com\/[^"]+\/issues"[^>]*>Report a problem</);
    expect(html.match(/<section class="panel/g)?.length).toBe(1);
    expect(html).toContain("ChaosEngineAI 1.2.3");
    expect(html).toContain(">Check for updates<");
    expect(html).toContain("Read the terms");
  });
});
