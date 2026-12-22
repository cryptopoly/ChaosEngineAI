import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { getRunningWork, type RunningWork } from "../../../api/models";
import { answerConfirm, subscribeConfirm, type ConfirmRequest } from "../../../utils/appConfirm";
import { confirmRestart, runningWorkLines } from "../restartConfirm";

vi.mock("../../../api/models", () => ({ getRunningWork: vi.fn() }));

const idle: RunningWork = { replies: 0, jobs: [], waiting: 0, downloads: [], installs: [] };
const busy: RunningWork = {
  replies: 2,
  jobs: [{ kind: "image", label: "Qwen-Image 2.1", step: 4, totalSteps: 40 }, { kind: "voice", label: "speech", step: 0, totalSteps: 0 }],
  waiting: 1,
  downloads: ["Qwen/Qwen3-8B-GGUF"],
  installs: ["gpuRuntime", "vLLM (WSL)"],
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
    await vi.waitFor(() => expect(asked?.message).toContain("could not check what is running"));
    answerConfirm(asked!.id, false);
    await expect(result).resolves.toBe(false);
  });
});
