import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({
  invoke: vi.fn(),
  isTauri: vi.fn(() => false),
}));

import { generateChatStream, type ReplyFailure } from "../api";
import { FIRST_ANSWER_MS } from "../api/replySilence";

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

/**
 * Build a fetch-like response whose body emits the given SSE chunks one at a
 * time. Each chunk is encoded as `data: <json>\n` so the api.ts parser sees
 * realistic line boundaries.
 */
function makeStreamResponse(events: object[]): Response {
  const encoder = new TextEncoder();
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const event of events) {
        controller.enqueue(encoder.encode(`data: ${JSON.stringify(event)}\n`));
      }
      controller.close();
    },
  });
  return new Response(stream, { status: 200, headers: { "Content-Type": "text/event-stream" } });
}

/**
 * Build a fetch mock that routes auth/session requests to a benign token
 * payload and chat-stream requests to the configured SSE response. Without
 * this, the chat stream call is preceded by an auth fetch that would otherwise
 * consume the same mocked response and break the test.
 */
function makeFetchMock(streamEvents: object[]): ReturnType<typeof vi.fn> {
  return vi.fn().mockImplementation((url: string) => {
    if (url.includes("/api/auth/session")) {
      return Promise.resolve(
        new Response(JSON.stringify({ apiToken: null }), { status: 200, headers: { "Content-Type": "application/json" } }),
      );
    }
    return Promise.resolve(makeStreamResponse(streamEvents));
  });
}

describe("generateChatStream phase events (Phase 2.0)", () => {
  it("invokes onPhase('prompt_eval') as soon as the backend emits it", async () => {
    const fetchMock = makeFetchMock(
      [
        { phase: "prompt_eval" },
        {
          done: true,
          session: { id: "s1", title: "x", updatedAt: "now", model: "m", cacheLabel: "f16", messages: [] },
          assistant: { role: "assistant", text: "" },
          runtime: {},
        },
      ],
    );
    vi.stubGlobal("fetch", fetchMock);

    const phaseCalls: Array<[string, number | undefined]> = [];
    await generateChatStream(
      { prompt: "hi" },
      {
        onToken: () => {},
        onPhase: (phase, ttft) => phaseCalls.push([phase, ttft]),
        onDone: () => {},
        onError: () => {},
      },
    );

    expect(phaseCalls).toEqual([["prompt_eval", undefined]]);
  });

  it("invokes onPhase('generating', ttftSeconds) on phase transition", async () => {
    const fetchMock = makeFetchMock(
      [
        { phase: "prompt_eval" },
        { phase: "generating", ttftSeconds: 0.42 },
        { token: "hi" },
        {
          done: true,
          session: { id: "s1", title: "x", updatedAt: "now", model: "m", cacheLabel: "f16", messages: [] },
          assistant: { role: "assistant", text: "hi" },
          runtime: {},
        },
      ],
    );
    vi.stubGlobal("fetch", fetchMock);

    const phaseCalls: Array<[string, number | undefined]> = [];
    await generateChatStream(
      { prompt: "hi" },
      {
        onToken: () => {},
        onPhase: (phase, ttft) => phaseCalls.push([phase, ttft]),
        onDone: () => {},
        onError: () => {},
      },
    );

    expect(phaseCalls).toEqual([
      ["prompt_eval", undefined],
      ["generating", 0.42],
    ]);
  });

  it("does not invoke onPhase when callback omitted", async () => {
    const fetchMock = makeFetchMock(
      [
        { phase: "prompt_eval" },
        {
          done: true,
          session: { id: "s1", title: "x", updatedAt: "now", model: "m", cacheLabel: "f16", messages: [] },
          assistant: { role: "assistant", text: "" },
          runtime: {},
        },
      ],
    );
    vi.stubGlobal("fetch", fetchMock);

    let errored = false;
    await generateChatStream(
      { prompt: "hi" },
      {
        onToken: () => {},
        onDone: () => {},
        onError: () => { errored = true; },
      },
    );

    expect(errored).toBe(false);
  });

  it("ignores unknown phase values", async () => {
    const fetchMock = makeFetchMock(
      [
        { phase: "weird_phase" },
        {
          done: true,
          session: { id: "s1", title: "x", updatedAt: "now", model: "m", cacheLabel: "f16", messages: [] },
          assistant: { role: "assistant", text: "" },
          runtime: {},
        },
      ],
    );
    vi.stubGlobal("fetch", fetchMock);

    const phaseCalls: Array<[string, number | undefined]> = [];
    await generateChatStream(
      { prompt: "hi" },
      {
        onToken: () => {},
        onPhase: (phase, ttft) => phaseCalls.push([phase, ttft]),
        onDone: () => {},
        onError: () => {},
      },
    );

    expect(phaseCalls).toEqual([]);
  });
});

describe("generateChatStream: Stop is not a timeout", () => {
  function abortableFetch() {
    return vi.fn().mockImplementation((url: string, init?: RequestInit) => {
      if (url.includes("/api/auth/session")) {
        return Promise.resolve(
          new Response(JSON.stringify({ apiToken: null }), { status: 200, headers: { "Content-Type": "application/json" } }),
        );
      }
      // A stream that never answers until it is aborted, like a reply that is still generating.
      return new Promise((_resolve, reject) => {
        const fail = () => reject(new DOMException("aborted", "AbortError"));
        if (init?.signal?.aborted) fail();
        else init?.signal?.addEventListener("abort", fail);
      });
    });
  }

  it("an abort from the Stop button calls onCancelled and raises no error", async () => {
    const fetchMock = abortableFetch();
    vi.stubGlobal("fetch", fetchMock);
    const stop = new AbortController();
    const errors: string[] = [];
    let cancelled = 0;
    const run = generateChatStream(
      { prompt: "count to 400" },
      { onToken: () => {}, onDone: () => {}, onError: (message) => errors.push(message), onCancelled: () => { cancelled += 1; } },
      stop,
    );
    await vi.waitFor(() => expect(fetchMock.mock.calls.some(([url]) => String(url).includes("/api/chat/generate/stream"))).toBe(true));
    stop.abort();
    await run;
    expect(errors).toEqual([]);
    expect(cancelled).toBe(1);
  });

  it("a backend that never answers is given up after half an hour", async () => {
    vi.useFakeTimers();
    try {
      vi.stubGlobal("fetch", abortableFetch());
      const run = record({ prompt: "hi" });
      await vi.advanceTimersByTimeAsync(FIRST_ANSWER_MS - 1000);
      expect(run.errors).toEqual([]);
      await vi.advanceTimersByTimeAsync(1000);
      await run.over;
      expect(run.errors).toEqual([["Streaming timed out", { kind: "silent" }]]);
      expect(run.cancelled()).toBe(0);
    } finally {
      vi.useRealTimers();
    }
  });
});

/** Run a stream and keep what it reports. */
function record(payload: Parameters<typeof generateChatStream>[0], more: { onNotSaved?: () => void } = {}) {
  const errors: Array<[string, ReplyFailure]> = [];
  let text = "";
  let cancelled = 0;
  let done = 0;
  const over = generateChatStream(payload, {
    onToken: (token) => { text += token; },
    onDone: () => { done += 1; },
    onCancelled: () => { cancelled += 1; },
    onError: (message, failure) => errors.push([message, failure]),
    ...more,
  });
  return { over, errors, text: () => text, cancelled: () => cancelled, done: () => done };
}

/** A stream the test writes to; an abort breaks it off, as in the browser. */
function openStream() {
  let controller!: ReadableStreamDefaultController<Uint8Array>;
  const body = new ReadableStream<Uint8Array>({ start: (c) => { controller = c; } });
  const encoder = new TextEncoder();
  vi.stubGlobal("fetch", vi.fn().mockImplementation((url: string, init?: RequestInit) => {
    if (url.includes("/api/auth/session")) {
      return Promise.resolve(new Response(JSON.stringify({ apiToken: null }), { status: 200 }));
    }
    init?.signal?.addEventListener("abort", () => controller.error(new DOMException("aborted", "AbortError")));
    return Promise.resolve(new Response(body, { status: 200 }));
  }));
  return {
    event: (event: object) => controller.enqueue(encoder.encode(`data: ${JSON.stringify(event)}\n\n`)),
    stillWorking: () => controller.enqueue(encoder.encode(": still working\n\n")),
    close: () => controller.close(),
    breakOff: () => controller.error(new TypeError("network error")),
  };
}

describe("generateChatStream: a reply is judged by silence, not by how long it takes (BC-03)", () => {
  beforeEach(() => { vi.useFakeTimers(); });
  afterEach(() => { vi.useRealTimers(); });
  const minutes = (n: number) => vi.advanceTimersByTimeAsync(n * 60_000);

  it("never cuts off a slow reply that is still arriving", async () => {
    const stream = openStream();
    const run = record({ prompt: "hi" });
    for (let n = 0; n < 5; n += 1) {
      await minutes(4);
      stream.event({ token: `${n} ` });
    }
    await minutes(4);
    stream.event({ done: true });
    stream.close();
    await run.over;
    expect([run.text(), run.done(), run.errors]).toEqual(["0 1 2 3 4 ", 1, []]);
  });

  it("waits for a long prompt, a tool or a render as long as the backend says it is at it", async () => {
    const stream = openStream();
    const run = record({ prompt: "hi" });
    stream.event({ phase: "prompt_eval" });
    for (let n = 0; n < 40; n += 1) {
      await minutes(1);
      stream.stillWorking();
    }
    stream.event({ token: "There." });
    stream.event({ toolCallStart: { id: "c1", name: "web_search" } });
    for (let n = 0; n < 40; n += 1) {
      await minutes(1);
      stream.stillWorking();
    }
    expect([run.text(), run.errors]).toEqual(["There.", []]);
    stream.event({ done: true });
    stream.close();
    await run.over;
    expect(run.done()).toBe(1);
  });

  it("gives up on a reply that goes silent in the middle, though the backend lives", async () => {
    const stream = openStream();
    const run = record({ prompt: "hi" });
    stream.event({ token: "Once " });
    for (let n = 0; n < 4; n += 1) {
      await minutes(1);
      stream.stillWorking();
    }
    await minutes(1);
    await run.over;
    expect(run.errors).toEqual([["Streaming timed out", { kind: "silent" }]]);
  });

  it("gives up when the backend stops answering while the prompt is read", async () => {
    const stream = openStream();
    const run = record({ prompt: "hi" });
    stream.event({ phase: "prompt_eval" });
    await minutes(5);
    await run.over;
    expect(run.errors).toEqual([["Streaming timed out", { kind: "silent" }]]);
  });
});

describe("generateChatStream: how a reply failed (SC-5)", () => {
  it("a stream that closes or breaks with no ending is an error, not a finished reply", async () => {
    for (const end of ["close", "breakOff"] as const) {
      const stream = openStream();
      const run = record({ prompt: "hi" });
      stream.event({ token: "Once " });
      await vi.waitFor(() => expect(run.text()).toBe("Once "));
      stream[end]();
      await run.over;
      expect(run.done()).toBe(0);
      expect(run.errors.map(([, failure]) => failure)).toEqual([{ kind: "cut" }]);
    }
  });

  it("a connection that breaks after the reply had ended is no error", async () => {
    const stream = openStream();
    const run = record({ prompt: "hi" });
    stream.event({ done: true });
    await vi.waitFor(() => expect(run.done()).toBe(1));
    stream.breakOff();
    await run.over;
    expect(run.errors).toEqual([]);
  });

  it("passes on which model stopped, with the thread and the runtime as they are now", async () => {
    const event = { error: "Tide 8B stopped working.", modelStopped: "Tide 8B", session: { id: "s1" }, runtime: { state: "idle" } };
    vi.stubGlobal("fetch", makeFetchMock([event]));
    const run = record({ prompt: "hi" });
    await run.over;
    expect(run.errors).toEqual([["Tide 8B stopped working.", {
      kind: "failed", modelStopped: "Tide 8B", session: { id: "s1" }, runtime: { state: "idle" },
    }]]);
  });

  it("says that the chats cannot be saved, and the reply is still a finished one (BC-23)", async () => {
    vi.stubGlobal("fetch", makeFetchMock([{ done: true, notSaved: true, session: { id: "s1" } }]));
    const onNotSaved = vi.fn();
    const run = record({ prompt: "hi" }, { onNotSaved });
    await run.over;
    expect(onNotSaved).toHaveBeenCalledTimes(1);
    expect(run.done()).toBe(1);
    expect(run.errors).toEqual([]);
  });

  it.each([
    ["A render is running.", 409],
    [{ message: "x", localized: "The disk is full.", say: { key: "of-a-newer-backend" } }, 500], // MS-11: never the raw object
  ])("a message the backend did not take is told apart from one whose reply failed: %j", async (detail, status) => {
    vi.stubGlobal("fetch", vi.fn().mockImplementation((url: string) => Promise.resolve(
      url.includes("/api/auth/session")
        ? new Response(JSON.stringify({ apiToken: null }), { status: 200 })
        : new Response(JSON.stringify({ detail }), { status }),
    )));
    const refused = record({ prompt: "hi" });
    await refused.over;
    expect(refused.errors).toEqual([[typeof detail === "string" ? detail : detail.localized, { kind: "refused" }]]);
  });
});
