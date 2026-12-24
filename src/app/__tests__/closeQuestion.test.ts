import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const shell = vi.hoisted(() => ({ invoke: vi.fn(async () => undefined), exit: vi.fn(async () => undefined) }));
vi.mock("@tauri-apps/api/core", () => ({ invoke: shell.invoke, isTauri: () => true }));
vi.mock("@tauri-apps/plugin-process", () => ({ exit: shell.exit, relaunch: vi.fn() }));
vi.mock("@tauri-apps/plugin-updater", () => ({ check: vi.fn() }));
vi.mock("@tauri-apps/plugin-dialog", () => ({ message: vi.fn() }));
vi.mock("../../api/models", () => ({ getRunningWork: vi.fn() }));

import { getRunningWork, type RunningWork } from "../../api/models";
import { answerConfirm, appConfirm, subscribeConfirm, type ConfirmRequest } from "../../utils/appConfirm";
import { answerClose } from "../useCloseQuestion";

const idle: RunningWork = { replies: 0, jobs: [], waiting: 0, downloads: [], installs: [], unchecked: [] };
const busy: RunningWork = { ...idle, jobs: [{ kind: "video", label: "Wan 2.2", step: 4, totalSteps: 40 }] };

describe("closing the app (D0319)", () => {
  let asked: ConfirmRequest | undefined;
  let stop: () => void;
  beforeEach(() => {
    shell.invoke.mockClear();
    shell.exit.mockClear();
    asked = undefined;
    stop = subscribeConfirm((queue) => { asked = queue[0]; });
  });
  afterEach(() => {
    stop();
    vi.useRealTimers();
  });

  it("closes at once when nothing is running", async () => {
    vi.mocked(getRunningWork).mockResolvedValue(idle);
    await answerClose();
    expect(shell.exit).toHaveBeenCalledWith(0);
    expect(shell.invoke).not.toHaveBeenCalled();
  });

  it("tells the shell to wait, names the work, and closes on yes", async () => {
    vi.mocked(getRunningWork).mockResolvedValue(busy);
    const answer = answerClose();
    await vi.waitFor(() => expect(asked?.message).toContain("Closing the app ends this work:\n• Video: Wan 2.2, step 4 of 40\n"));
    expect(shell.invoke.mock.calls).toEqual([["hold_close"]]);
    expect(shell.exit).not.toHaveBeenCalled();
    answerConfirm(asked!.id, true);
    await answer;
    expect(shell.exit).toHaveBeenCalledTimes(1);
  });

  it("stays on no, and tells the shell so the next press asks again", async () => {
    vi.mocked(getRunningWork).mockResolvedValue(busy);
    const answer = answerClose();
    await vi.waitFor(() => expect(asked).toBeDefined());
    answerConfirm(asked!.id, false);
    await answer;
    expect(shell.invoke.mock.calls).toEqual([["hold_close"], ["stay_open"]]);
    expect(shell.exit).not.toHaveBeenCalled();
  });

  it("asks before the shell gives up on a backend that does not answer", async () => {
    vi.useFakeTimers();
    vi.mocked(getRunningWork).mockReturnValue(new Promise(() => undefined));
    const answer = answerClose();
    await vi.advanceTimersByTimeAsync(1600);
    expect(shell.invoke.mock.calls).toEqual([["hold_close"]]);
    expect(asked?.message).toContain("could not check everything that may be running. Closing it ends any reply");
    answerConfirm(asked!.id, true);
    await answer;
    expect(shell.exit).toHaveBeenCalledTimes(1);
  });

  it("closes without a question while the terms screen is up: it would lie behind it", async () => {
    vi.mocked(getRunningWork).mockResolvedValue(busy);
    await answerClose(true);
    expect(shell.exit).toHaveBeenCalledWith(0);
    expect(shell.invoke).not.toHaveBeenCalled();
    expect(asked).toBeUndefined();
  });

  it("shows before a question that is already open, which is there again afterwards", async () => {
    vi.mocked(getRunningWork).mockResolvedValue(busy);
    const earlier = appConfirm("Delete this chat?");
    const answer = answerClose();
    await vi.waitFor(() => expect(asked?.title).toBe("Close the app?"));
    answerConfirm(asked!.id, false);
    await answer;
    expect(asked?.message).toBe("Delete this chat?");
    answerConfirm(asked!.id, false);
    await earlier;
  });
});
