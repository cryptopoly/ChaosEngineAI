import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (_k: string, o?: { defaultValue?: string }) => o?.defaultValue ?? _k }),
}));

import source from "../DataDirRestartModal.tsx?raw";
import imageTabs from "../ImageTabs.tsx?raw";
import videoTabs from "../VideoTabs.tsx?raw";
import { DataDirRestartModal } from "../DataDirRestartModal";

type Props = Parameters<typeof DataDirRestartModal>[0];

function render(leftBehind?: string[], kept: string[] = []): string {
  const props = {
    dataDirRestartPrompt: {
      migration: { copied: ["settings.json"], skipped: kept, kept, leftBehind, from: "C:\\old", to: "D:\\new" },
    },
    setDataDirRestartPrompt: () => undefined,
    setBusyAction: () => undefined,
    setBackendOnline: () => undefined,
    setError: () => undefined,
    refreshWorkspace: async () => undefined,
    activeChatId: "",
  } as unknown as Props;
  return renderToStaticMarkup(<DataDirRestartModal {...props} />);
}

describe("DataDirRestartModal", () => {
  it("names each media folder that stays in the old place", () => {
    const html = render(["C:\\old\\images", "C:\\old\\storyboards\\p1\\media"]);
    expect(html).toContain("stay in the old folder");
    expect(html).toContain("C:\\old\\images");
    expect(html).toContain("C:\\old\\storyboards\\p1\\media");
  });

  it("says nothing about media when every folder was copied", () => {
    expect(render([])).not.toContain("stay in the old folder");
    expect(render(undefined)).not.toContain("stay in the old folder");
  });

  it("says what happens to chats written before the restart (BC-13)", () => {
    expect(render()).toContain("before the restart are brought over too");
    expect(render([], ["chat-sessions.json"])).toContain("stay in the old folder. Nothing is deleted.");
  });

  it("asks before it restarts over running work, and stays open after a no", () => {
    expect(source.indexOf("if (!(await confirmRestart())) return;")).toBeGreaterThan(-1);
    expect(source.indexOf("if (!(await confirmRestart())) return;")).toBeLessThan(source.indexOf("setBusyAction("));
    expect(source.indexOf("if (!(await confirmRestart())) return;")).toBeLessThan(source.lastIndexOf("setDataDirRestartPrompt(null)"));
  });

  it("so do the restarts of Image and Video Studio, their own after an install too", () => {
    for (const tabs of [imageTabs, videoTabs]) {
      expect(tabs.match(/onRestartServer=/g)).toHaveLength(1);
      expect(tabs).toContain("onRestartServer={() => void confirmRestart().then((yes) => { if (yes) void handleRestartServer(); })}");
    }
  });

  it("is a labelled modal dialog (B0251)", () => {
    const html = render([]);
    expect(html).toContain('role="dialog"');
    expect(html).toContain('aria-modal="true"');
    expect(html).toMatch(/aria-labelledby="([^"]+)"[\s\S]*<h3 id="\1"/);
  });
});
