import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { getRunningWork, type RunningWork } from "../../../api/models";
import { answerConfirm, subscribeConfirm, type ConfirmRequest } from "../../../utils/appConfirm";
import { confirmRestart, runningWorkLines } from "../restartConfirm";

vi.mock("../../../api/models", () => ({ getRunningWork: vi.fn() }));

const idle: RunningWork = { replies: 0, jobs: [], waiting: 0, downloads: [], installs: [], unchecked: [] };
const busy: RunningWork = {
  replies: 2,
  jobs: [{ kind: "image", label: "Qwen-Image 2.1", step: 4, totalSteps: 40 }, { kind: "voice", label: "speech", step: 0, totalSteps: 0 }],
  waiting: 1,
  downloads: ["Qwen/Qwen3-8B-GGUF"],
  installs: ["gpuRuntime", "vLLM (WSL)"],
  unchecked: [],
};

describe("the question before a restart (SC-11)", () => {
  let asked: ConfirmRequest | undefined;
  let stop: () => void;
  beforeEach(() => {
    asked = undefined;
    stop = subscribeConfirm((queue) => { asked = queue[0]; });
  });
  afterEach(() => stop());

  it("restarts at once when nothing is running", async () => {
    vi.mocked(getRunningWork).mockResolvedValue(idle);
    await expect(confirmRestart()).resolves.toBe(true);
    expect(asked).toBeUndefined();
  });

  it("names each thing that would be lost", () => {
    expect(runningWorkLines(busy)).toEqual([
      "Image: Qwen-Image 2.1, step 4 of 40",
      "Voice: speech",
      "1 job waiting to start",
      "2 chat or API replies",
      "Download: Qwen/Qwen3-8B-GGUF",
      "Install: GPU runtime",
      "Install: vLLM (WSL)",
    ]);
  });

  it("names a film export, a project's run, a model load and Keep going, with or without a detail", () => {
    const job = (kind: string, label = "", step = 0, totalSteps = 0) => ({ kind, label, step, totalSteps });
    expect(runningWorkLines({ ...idle, jobs: [job("filmExport", "harbour.mp4, 42%"), job("shots", "", 2, 8), job("load"), job("load", "Qwen3-8B"), job("keepGoing")], installs: ["musicCopy"] })).toEqual([
      "Film export: harbour.mp4, 42%",
      "Studio Projects, shots: step 2 of 8",
      "Loading model",
      "Loading model: Qwen3-8B",
      "Keep going",
      "Install: copy of the music weights",
    ]);
  });

  it("says that not everything could be checked, below what it found or, with nothing found, on its own", async () => {
    vi.mocked(getRunningWork).mockResolvedValue({ ...busy, unchecked: ["modelMove"] });
    let result = confirmRestart();
    await vi.waitFor(() => expect(asked?.message).toContain("• Install: vLLM (WSL)\n• More may be running: the app could not check everything\n"));
    answerConfirm(asked!.id, false);
    await expect(result).resolves.toBe(false);

    vi.mocked(getRunningWork).mockResolvedValue({ ...idle, unchecked: ["modelMove"] });
    result = confirmRestart();
    await vi.waitFor(() => expect(asked?.message).toMatch(/^The app could not check everything that may be running\. A restart ends any reply, .* not finished\.$/));
    answerConfirm(asked!.id, false);
    await expect(result).resolves.toBe(false);
  });

  it.each([[true], [false]])("asks while work is running, and the answer decides (%s)", async (answer) => {
    vi.mocked(getRunningWork).mockResolvedValue(busy);
    const result = confirmRestart();
    await vi.waitFor(() => expect(asked?.message).toContain("• Image: Qwen-Image 2.1, step 4 of 40\n• Voice: speech"));
    expect(asked?.tone).toBe("danger");
    answerConfirm(asked!.id, answer);
    await expect(result).resolves.toBe(answer);
  });

  it("a second press while it checks or asks starts nothing", async () => {
    vi.mocked(getRunningWork).mockResolvedValue(busy);
    const first = confirmRestart();
    await expect(confirmRestart()).resolves.toBe(false);
    await vi.waitFor(() => expect(asked).toBeDefined());
    answerConfirm(asked!.id, true);
    await expect(first).resolves.toBe(true);
    expect(asked).toBeUndefined();
  });

  it("asks when the check itself fails, instead of restarting", async () => {
    vi.mocked(getRunningWork).mockRejectedValue(new Error("timed out"));
    const result = confirmRestart();
    await vi.waitFor(() => expect(asked?.message).toContain("could not check everything that may be running"));
    answerConfirm(asked!.id, false);
    await expect(result).resolves.toBe(false);
  });

  describe("to install an update", () => {
    const page = (...fields: { value: string; readOnly?: boolean }[]) =>
      vi.stubGlobal("document", { querySelectorAll: () => fields.map((field) => ({ readOnly: false, ...field })) });
    afterEach(() => vi.unstubAllGlobals());

    it("goes on at once when nothing is running or typed", async () => {
      page({ value: "  " }, { value: "a log", readOnly: true });
      vi.mocked(getRunningWork).mockResolvedValue(idle);
      await expect(confirmRestart("0.11.0")).resolves.toBe(true);
      expect(asked).toBeUndefined();
    });

    it("asks the same question with Restart now and Later", async () => {
      page();
      vi.mocked(getRunningWork).mockResolvedValue(busy);
      const result = confirmRestart("0.11.0");
      await vi.waitFor(() => expect(asked?.message).toContain("A restart ends this work:\n• Image: Qwen-Image 2.1, step 4 of 40\n"));
      expect(asked).toMatchObject({ title: "Restart to install version 0.11.0?", confirmLabel: "Restart now", cancelLabel: "Later" });
      answerConfirm(asked!.id, false);
      await expect(result).resolves.toBe(false);
    });

    it("asks when only text is typed on the open page; the restart of the server alone does not", async () => {
      page({ value: "A harbour at dawn" });
      vi.mocked(getRunningWork).mockResolvedValue(idle);
      await expect(confirmRestart()).resolves.toBe(true);
      const result = confirmRestart("0.11.0");
      await vi.waitFor(() => expect(asked?.message).toContain("• Text on the open page: check that it is sent or saved\n"));
      answerConfirm(asked!.id, true);
      await expect(result).resolves.toBe(true);
    });
  });
});
