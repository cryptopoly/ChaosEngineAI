import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({
  invoke: vi.fn(),
  isTauri: vi.fn(() => false),
}));

import { cancelBenchmark, checkBackend, convertModel, deleteBenchmark, generateChat, getWorkspace, loadModel, searchHub } from "./api";
import { mockWorkspace } from "./mockData";

const stubSession = {
  id: "session-1",
  title: "New chat",
  updatedAt: "2026-04-13 12:00:00",
  model: "Preview model",
  modelRef: null,
  modelSource: null,
  modelPath: null,
  modelBackend: null,
  cacheLabel: "Native f16",
  messages: [
    { role: "user" as const, text: "Hello there" },
    { role: "assistant" as const, text: "Hi.", metrics: null },
  ],
};

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("desktop api helpers", () => {
  it("throws when the sidecar is unavailable (no mock fallback)", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new Error("offline")));

    await expect(getWorkspace()).rejects.toThrow("offline");
  });

  it("treats the backend as online when the session endpoint responds after health fails", async () => {
    const fetchMock = vi.fn()
      .mockRejectedValueOnce(new Error("health failed"))
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({ apiToken: "token" }),
      });
    vi.stubGlobal("fetch", fetchMock);

    await expect(checkBackend()).resolves.toBe(true);
    expect(fetchMock).toHaveBeenLastCalledWith(
      "http://127.0.0.1:8876/api/auth/session",
      expect.any(Object),
    );
  });

  it("posts model load payloads to the sidecar", async () => {
    const mockRuntime = {
      ...mockWorkspace.runtime,
      loadedModel: {
        ref: "nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF",
        name: "Nemotron 3 Nano 4B GGUF",
        source: "catalog",
        backend: "llama.cpp",
        path: null,
        cacheBits: 0,
        fp16Layers: 0,
        contextTokens: 8192,
        runtimeTarget: "nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF",
      },
    };
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ runtime: mockRuntime }),
    });
    vi.stubGlobal("fetch", fetchMock);

    const runtime = await loadModel({ modelRef: "nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF" });

    expect(runtime.loadedModel?.name).toBe("Nemotron 3 Nano 4B GGUF");
    expect(fetchMock).toHaveBeenCalledWith(
      "http://127.0.0.1:8876/api/models/load",
      expect.objectContaining({ method: "POST" }),
    );
  });

  it("posts chat generation payloads to the sidecar", async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({
        session: stubSession,
        assistant: stubSession.messages[1],
        runtime: mockWorkspace.runtime,
      }),
    });
    vi.stubGlobal("fetch", fetchMock);

    const result = await generateChat({ prompt: "Hello there" });

    expect(result.assistant.role).toBe("assistant");
    expect(fetchMock).toHaveBeenCalledWith(
      "http://127.0.0.1:8876/api/chat/generate",
      expect.objectContaining({ method: "POST" }),
    );
  });

  it("asks the backend to stop the running benchmark", async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, json: async () => ({ cancelled: true }) });
    vi.stubGlobal("fetch", fetchMock);

    expect(await cancelBenchmark()).toEqual({ cancelled: true });
    expect(fetchMock).toHaveBeenCalledWith(
      "http://127.0.0.1:8876/api/benchmarks/cancel",
      expect.objectContaining({ method: "POST" }),
    );
  });

  it("deletes one benchmark run by id and returns the runs that are left", async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ deleted: "bench-1/odd id", benchmarks: [] }),
    });
    vi.stubGlobal("fetch", fetchMock);

    const result = await deleteBenchmark("bench-1/odd id");

    expect(result).toEqual({ deleted: "bench-1/odd id", benchmarks: [] });
    expect(fetchMock).toHaveBeenCalledWith(
      "http://127.0.0.1:8876/api/benchmarks/bench-1%2Fodd%20id",
      expect.objectContaining({ method: "DELETE" }),
    );
  });

  it("posts conversion payloads to the sidecar", async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({
        conversion: {
          sourceLabel: "model.gguf",
          hfRepo: "google/gemma-4-E4B-it",
          outputPath: "/tmp/gemma-4-e4b-it-mlx",
          quantize: true,
          qBits: 4,
          dtype: "float16",
          log: "converted",
        },
        library: mockWorkspace.library,
        runtime: mockWorkspace.runtime,
      }),
    });
    vi.stubGlobal("fetch", fetchMock);

    const result = await convertModel({ path: "/tmp/model.gguf", hfRepo: "google/gemma-4-E4B-it" });

    expect(result.conversion.outputPath).toContain("gemma-4-e4b-it-mlx");
    expect(fetchMock).toHaveBeenCalledWith(
      "http://127.0.0.1:8876/api/models/convert",
      expect.objectContaining({ method: "POST" }),
    );
  });

  it("asks the hub search endpoint for the chosen order and page", async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ results: [], nextCursor: null, exact: false, error: null }),
    });
    vi.stubGlobal("fetch", fetchMock);

    await searchHub("glm", "likes", "abc");
    // The Hub cannot order by size: "smallest that fits" loads its most downloaded and orders those.
    await searchHub("glm", "smallest");

    expect(fetchMock).toHaveBeenCalledWith(
      "http://127.0.0.1:8876/api/models/hub-search?q=glm&sort=likes&cursor=abc",
      expect.any(Object),
    );
    expect(fetchMock).toHaveBeenCalledWith(
      "http://127.0.0.1:8876/api/models/hub-search?q=glm&sort=downloads",
      expect.any(Object),
    );
  });
});
