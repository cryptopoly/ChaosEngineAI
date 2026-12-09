import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { ConfirmDialog } from "../AppConfirmHost";
import { answerConfirm, appConfirm, appConfirmAction, subscribeConfirm, type ConfirmRequest } from "../../utils/appConfirm";

describe("appConfirm", () => {
  it("answers no when no dialog host is mounted, so nothing destructive runs unasked", async () => {
    expect(await appConfirm("Delete it?")).toBe(false);
  });

  it("queues the ask for the host and resolves with the button pressed", async () => {
    let seen: readonly ConfirmRequest[] = [];
    const stop = subscribeConfirm((queue) => { seen = queue; });
    try {
      const yes = appConfirm("Load it?", { confirmLabel: "Load anyway" });
      const no = appConfirm("Delete it?");
      expect(seen.map((r) => r.message)).toEqual(["Load it?", "Delete it?"]);
      answerConfirm(seen[0].id, true);
      expect(seen.map((r) => r.message)).toEqual(["Delete it?"]);
      answerConfirm(seen[0].id, false);
      expect(await yes).toBe(true);
      expect(await no).toBe(false);
    } finally {
      stop();
    }
  });

  it("answers what is still open with no when the last host goes away", async () => {
    const stop = subscribeConfirm(() => undefined);
    const pending = appConfirm("Stop it?");
    stop();
    expect(await pending).toBe(false);
  });

  it("names the action and marks deleting and stopping as destructive", async () => {
    let seen: readonly ConfirmRequest[] = [];
    const stop = subscribeConfirm((queue) => { seen = queue; });
    try {
      const pending = appConfirmAction("Delete the run?", "delete");
      expect(seen[0]).toMatchObject({ confirmLabel: "Delete", tone: "danger" });
      answerConfirm(seen[0].id, false);
      await pending;
      const move = appConfirmAction("Move 40 GB?", "move");
      expect(seen[0]).toMatchObject({ confirmLabel: "Move", tone: "default" });
      answerConfirm(seen[0].id, true);
      expect(await move).toBe(true);
    } finally {
      stop();
    }
  });
});

describe("the confirm dialog", () => {
  const request = (extra: Partial<ConfirmRequest> = {}): ConfirmRequest => ({
    id: 7, message: "First line\n\nSecond line", resolve: vi.fn(), ...extra,
  });

  it("is an app dialog with the message, Cancel first and the confirm label", () => {
    const html = renderToStaticMarkup(<ConfirmDialog request={request({ confirmLabel: "Load anyway", title: "This may not fit right now" })} />);
    expect(html).toContain('role="alertdialog"');
    expect(html).toContain("modal-overlay");
    expect(html).toContain("This may not fit right now");
    expect(html).toContain("First line\n\nSecond line");
    expect(html.indexOf(">Cancel<")).toBeLessThan(html.indexOf(">Load anyway<"));
    expect(html).toContain("primary-button");
  });

  it("draws a destructive ask with the danger button and a default title", () => {
    const html = renderToStaticMarkup(<ConfirmDialog request={request({ tone: "danger", confirmLabel: "Delete" })} />);
    expect(html).toContain("danger-button");
    expect(html).toContain("Please confirm");
  });
});

// Every app source file, as text (tests and locale files left out).
const sources = import.meta.glob(["../../**/*.{ts,tsx}", "!../../**/__tests__/**", "!../../**/*.test.{ts,tsx}"], {
  query: "?raw", import: "default", eager: true,
}) as Record<string, string>;

describe("platform dialogs", () => {
  it("are not used anywhere in the app: every ask goes through appConfirm", () => {
    expect(Object.keys(sources).length).toBeGreaterThan(100);
    const offenders = Object.entries(sources)
      .filter(([, text]) => /\bwindow\.(confirm|alert|prompt)\s*\(/.test(text.replace(/\/\/.*$|\/\*[\s\S]*?\*\//gm, "")))
      .map(([path]) => path);
    expect(offenders).toEqual([]);
  });
});
