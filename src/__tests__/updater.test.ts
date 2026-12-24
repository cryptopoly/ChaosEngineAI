import i18next from "i18next";
import { beforeEach, describe, expect, it, vi } from "vitest";

const mocks = vi.hoisted(() => ({ check: vi.fn(), message: vi.fn(), relaunch: vi.fn(), confirmRestart: vi.fn() }));
vi.mock("@tauri-apps/plugin-updater", () => ({ check: mocks.check }));
vi.mock("@tauri-apps/plugin-process", () => ({ relaunch: mocks.relaunch }));
vi.mock("@tauri-apps/plugin-dialog", () => ({ message: mocks.message }));
vi.mock("../features/server/restartConfirm", () => ({ confirmRestart: mocks.confirmRestart }));

type Event = { event: string; data?: { contentLength?: number; chunkLength?: number } };

type Answer = { resolve: (update: unknown) => void; reject: (reason: unknown) => void };

/** A download the test moves along by hand. */
function makeUpdate(version = "0.11.0", body?: string) {
  let hear: (event: Event) => void = () => undefined;
  let settle: { resolve: () => void; reject: (reason: unknown) => void } | null = null;
  return {
    version,
    currentVersion: "0.10.0",
    body,
    install: vi.fn(async () => undefined),
    download: vi.fn((onEvent: typeof hear) => {
      hear = onEvent;
      return new Promise<void>((resolve, reject) => { settle = { resolve, reject }; });
    }),
    started: (contentLength?: number) => hear({ event: "Started", data: { contentLength } }),
    chunk: (chunkLength: number) => hear({ event: "Progress", data: { chunkLength } }),
    finish: () => settle!.resolve(),
    break: (reason: unknown) => settle!.reject(reason),
  };
}

let updater: typeof import("../updater");
const store = new Map<string, string>();

beforeEach(async () => {
  for (const mock of Object.values(mocks)) mock.mockReset();
  mocks.confirmRestart.mockResolvedValue(true);
  store.clear();
  vi.stubGlobal("window", { localStorage: { getItem: (key: string) => store.get(key) ?? null, setItem: (key: string, value: string) => store.set(key, value) } });
  vi.stubGlobal("navigator", { onLine: true });
  vi.resetModules();
  updater = await import("../updater");
});

/** Offered, downloaded and ready. */
async function downloaded(update = makeUpdate()) {
  mocks.check.mockResolvedValue(update);
  await updater.checkForUpdates({ silent: true });
  const download = updater.downloadUpdate();
  update.finish();
  await download;
  return update;
}

describe("the check", () => {
  it("tells the person they are up to date when they asked, and nothing at the start", async () => {
    mocks.check.mockResolvedValue(null);
    await updater.checkForUpdates({ silent: true });
    expect(mocks.message).not.toHaveBeenCalled();
    await updater.checkForUpdates();
    expect(mocks.message).toHaveBeenCalledWith("You're on the latest version of ChaosEngineAI.", { title: "No updates", kind: "info" });
    expect(updater.updateState.get()).toBeNull();
  });

  it("offers a version with the first lines of its notes and downloads nothing yet", async () => {
    const update = makeUpdate("0.11.0", "## New\n\n- **Faster** [chat](https://example.com)\n");
    mocks.check.mockResolvedValue(update);
    await updater.checkForUpdates({ silent: true });
    expect(updater.updateState.get()).toEqual({ step: "offered", version: "0.11.0", current: "0.10.0", notes: ["New", "Faster chat"] });
    expect(update.download).not.toHaveBeenCalled();
  });

  it("stays quiet when it fails at the start, and says it when the person asked", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    mocks.check.mockRejectedValue("error sending request for url (https://example.com/latest.json)");
    await updater.checkForUpdates({ silent: true });
    expect(updater.updateState.get()).toBeNull();
    await updater.checkForUpdates();
    expect(updater.updateState.get()).toMatchObject({ step: "failed", at: "check", offline: true, raw: "error sending request for url (https://example.com/latest.json)" });
    mocks.check.mockRejectedValue("Could not fetch a valid release JSON from the remote");
    await updater.checkForUpdates();
    expect(updater.updateState.get()).toMatchObject({ step: "failed", at: "check", offline: false });
  });

  it("does not offer a skipped version at the next start; by hand it does, and a newer one is offered", async () => {
    mocks.check.mockResolvedValue(makeUpdate());
    await updater.checkForUpdates({ silent: true });
    updater.skipUpdate();
    expect(updater.updateState.get()).toBeNull();

    vi.resetModules();
    updater = await import("../updater");
    await updater.checkForUpdates({ silent: true });
    expect(updater.updateState.get()).toBeNull();
    await updater.checkForUpdates();
    expect(updater.updateState.get()).toMatchObject({ step: "offered", version: "0.11.0" });

    vi.resetModules();
    updater = await import("../updater");
    mocks.check.mockResolvedValue(makeUpdate("0.12.0"));
    await updater.checkForUpdates({ silent: true });
    expect(updater.updateState.get()).toMatchObject({ step: "offered", version: "0.12.0" });
  });

  it("asks the server once for a check by hand while the one at the start runs, and shows what it finds", async () => {
    store.set("updater.skippedVersion", "0.11.0");
    let answer: (update: unknown) => void = () => undefined;
    mocks.check.mockReturnValue(new Promise((resolve) => { answer = resolve; }));
    const both = [updater.checkForUpdates({ silent: true }), updater.checkForUpdates()];
    answer(makeUpdate());
    await Promise.all(both);
    expect(mocks.check).toHaveBeenCalledTimes(1);
    expect(updater.updateState.get()).toMatchObject({ step: "offered" });
  });

  it.each([
    ["finds the version again", (answer: Answer) => answer.resolve(makeUpdate())],
    ["finds nothing", (answer: Answer) => answer.resolve(null)],
    ["fails", (answer: Answer) => answer.reject("timed out")],
  ])("leaves a download alone that began before its answer, when it %s", async (_, settle) => {
    const update = makeUpdate();
    mocks.check.mockResolvedValueOnce(update);
    await updater.checkForUpdates({ silent: true });
    let answer!: Answer;
    mocks.check.mockReturnValue(new Promise((resolve, reject) => { answer = { resolve, reject }; }));
    const check = updater.checkForUpdates();
    const download = updater.downloadUpdate();
    settle(answer);
    await check;
    expect(updater.updateState.get()).toMatchObject({ step: "downloading" });
    expect(mocks.message).not.toHaveBeenCalled();
    update.finish();
    await download;
    expect(updater.updateState.get()).toMatchObject({ step: "ready" });
  });

  it("Later on the offer puts it away for this session: the next start offers it again", async () => {
    mocks.check.mockResolvedValue(makeUpdate());
    await updater.checkForUpdates({ silent: true });
    updater.dismissUpdate();
    expect(updater.updateState.get()).toBeNull();
    expect(store.size).toBe(0);
  });
});

describe("the download", () => {
  it("shows its percent and ends in the offer to restart, with nothing installed (FS-01)", async () => {
    const update = makeUpdate();
    mocks.check.mockResolvedValue(update);
    await updater.checkForUpdates({ silent: true });
    const shown: unknown[] = [];
    updater.updateState.subscribe(() => {
      const state = updater.updateState.get();
      if (state?.step === "downloading") shown.push(state.percent);
    });
    const download = updater.downloadUpdate();
    update.started(1000);
    for (let i = 0; i < 100; i += 1) update.chunk(5);
    update.finish();
    await download;
    expect(shown).toEqual([null, ...Array.from({ length: 50 }, (_, i) => i + 1)]);
    expect(updater.updateState.get()).toEqual({ step: "ready", version: "0.11.0", later: false });
    expect(update.install).not.toHaveBeenCalled();
    expect(mocks.relaunch).not.toHaveBeenCalled();
  });

  it("says that it failed, although the check at the start was silent, and can be tried again (FS-02)", async () => {
    const update = makeUpdate();
    mocks.check.mockResolvedValue(update);
    await updater.checkForUpdates({ silent: true });
    let download = updater.downloadUpdate();
    update.break("Download request failed with status: 404 Not Found");
    await download;
    expect(updater.updateState.get()).toEqual({
      step: "failed", at: "download", version: "0.11.0", current: "0.10.0", offline: false, raw: "Download request failed with status: 404 Not Found",
    });
    download = updater.downloadUpdate();
    update.finish();
    await download;
    expect(updater.updateState.get()).toMatchObject({ step: "ready" });
  });

  it("does not wait for ever for a connection that brings nothing, and what comes later changes nothing", async () => {
    vi.useFakeTimers();
    try {
      const update = makeUpdate();
      mocks.check.mockResolvedValue(update);
      await updater.checkForUpdates({ silent: true });
      const download = updater.downloadUpdate();
      update.started(100);
      await vi.advanceTimersByTimeAsync(80_000);
      update.chunk(10); // slow, but alive
      await vi.advanceTimersByTimeAsync(80_000);
      expect(updater.updateState.get()).toMatchObject({ step: "downloading", percent: 10 });
      // In a language whose words say nothing of a connection it is told by its name.
      const words = vi.spyOn(i18next, "t").mockReturnValue("Nichts kam an" as never);
      await vi.advanceTimersByTimeAsync(10_000);
      await download;
      words.mockRestore();
      expect(updater.updateState.get()).toMatchObject({ step: "failed", at: "download", offline: true, raw: "Nichts kam an" });
      update.chunk(10);
      update.finish();
      await vi.advanceTimersByTimeAsync(0);
      expect(updater.updateState.get()).toMatchObject({ step: "failed" });
    } finally {
      vi.useRealTimers();
    }
  });
});

describe("the install", () => {
  it("asks before it installs, since Windows ends the app there, and then restarts", async () => {
    const update = await downloaded();
    const order: string[] = [];
    mocks.confirmRestart.mockImplementation(async (version) => { order.push(`ask ${version}`); return true; });
    update.install.mockImplementation(async () => { order.push("install"); return undefined; });
    mocks.relaunch.mockImplementation(async () => { order.push("restart"); });
    await updater.installUpdate();
    expect(order).toEqual(["ask 0.11.0", "install", "restart"]);
  });

  it("Later keeps the download for this session, whether said in the line or in the question", async () => {
    const update = await downloaded();
    updater.dismissUpdate();
    expect(updater.updateState.get()).toEqual({ step: "ready", version: "0.11.0", later: true });
    await updater.checkForUpdates({ silent: true });
    await updater.checkForUpdates();
    expect(updater.updateState.get()).toMatchObject({ step: "ready" });
    expect(mocks.check).toHaveBeenCalledTimes(1);
    mocks.confirmRestart.mockResolvedValue(false);
    await updater.installUpdate();
    expect(update.install).not.toHaveBeenCalled();
    mocks.confirmRestart.mockResolvedValue(true);
    await updater.installUpdate();
    expect(update.install).toHaveBeenCalledTimes(1);
    expect(update.download).toHaveBeenCalledTimes(1);
  });

  it("says that it failed, does not restart, and keeps the download for another try", async () => {
    const update = await downloaded();
    update.install.mockRejectedValueOnce("failed to unpack the update: No space left on device (os error 28)");
    await updater.installUpdate();
    expect(updater.updateState.get()).toMatchObject({ step: "failed", at: "install", offline: false, raw: "failed to unpack the update: No space left on device (os error 28)" });
    expect(mocks.relaunch).not.toHaveBeenCalled();
    updater.dismissUpdate();
    expect(updater.updateState.get()).toEqual({ step: "ready", version: "0.11.0", later: true });
    await updater.installUpdate();
    expect(mocks.relaunch).toHaveBeenCalledTimes(1);
  });
});

describe("the notes", () => {
  it("are at most five plain lines, long ones cut", () => {
    const notes = ["# v0.11.0", "", "* `one`", "1. two", "> three", "![shot](x.png)", "x".repeat(200), "six"].join("\r\n");
    expect(updater.firstLines(notes)).toEqual(["v0.11.0", "one", "two", "three", "shot"]);
    expect(updater.firstLines("x".repeat(200))).toEqual([`${"x".repeat(160)}…`]);
    expect(updater.firstLines("<b>bold</b> 2 * 3")).toEqual(["<b>bold</b> 2 * 3"]); // text, not markup
    expect(updater.firstLines(undefined)).toEqual([]);
    expect(updater.firstLines("  \n")).toEqual([]);
  });
});
