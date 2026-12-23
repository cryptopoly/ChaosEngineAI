import { isValidElement, type ReactElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (_k: string, o?: { defaultValue?: string }) => o?.defaultValue ?? _k }),
}));

const confirmRestart = vi.hoisted(() => vi.fn());
vi.mock("../../features/server/restartConfirm", () => ({ confirmRestart }));
const invoke = vi.hoisted(() => vi.fn(async () => undefined));
vi.mock("@tauri-apps/api/core", () => ({ invoke, isTauri: () => false }));
vi.mock("../../api", async (original) => ({ ...(await original<Record<string, unknown>>()), checkBackend: async () => true }));

import { DataDirRestartModal } from "../DataDirRestartModal";

type Props = Parameters<typeof DataDirRestartModal>[0];

/** The first button of that class in what a component drew, without a page. */
function button(node: ReactNode, className: string): ReactElement<{ onClick: () => Promise<void> }> | null {
  if (Array.isArray(node)) return node.reduce((hit, child) => hit ?? button(child, className), null);
  if (!isValidElement<{ className?: string; children?: ReactNode }>(node)) return null;
  return node.type === "button" && node.props.className === className ? (node as ReactElement<{ onClick: () => Promise<void> }>) : button(node.props.children, className);
}

function modalProps(leftBehind?: string[], kept: string[] = []): Props {
  return {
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
}

const render = (leftBehind?: string[], kept?: string[]) => renderToStaticMarkup(<DataDirRestartModal {...modalProps(leftBehind, kept)} />);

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

  it("asks before it restarts over running work, and stays open after a no", async () => {
    const setDataDirRestartPrompt = vi.fn();
    let drawn: ReactNode;
    const Probe = () => (drawn = DataDirRestartModal({ ...modalProps([]), setDataDirRestartPrompt }));
    renderToStaticMarkup(<Probe />);
    const restart = button(drawn, "primary-button")!.props.onClick;
    confirmRestart.mockResolvedValueOnce(false);
    await restart();
    expect(confirmRestart).toHaveBeenCalledTimes(1);
    expect(setDataDirRestartPrompt).not.toHaveBeenCalled();
    expect(invoke).not.toHaveBeenCalled();
    confirmRestart.mockResolvedValueOnce(true);
    await restart();
    expect(setDataDirRestartPrompt).toHaveBeenCalledWith(null);
    expect(invoke).toHaveBeenCalledWith("restart_backend_sidecar");
  });

  it("is a labelled modal dialog (B0251)", () => {
    const html = render([]);
    expect(html).toContain('role="dialog"');
    expect(html).toContain('aria-modal="true"');
    expect(html).toMatch(/aria-labelledby="([^"]+)"[\s\S]*<h3 id="\1"/);
  });
});
