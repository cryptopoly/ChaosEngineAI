import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { speakQueueLineKey } from "../speakQueue";

describe("speakQueueLineKey", () => {
  it("says nothing unless the request waits", () => {
    expect(speakQueueLineKey(null, null)).toBeNull();
    expect(speakQueueLineKey({ waiting: false, position: 0, agentAhead: false, runningKind: null }, "mine")).toBeNull();
  });

  it("says nothing in the window whose speech is running while another one waits (SND-04)", () => {
    const others = { waiting: true, position: 1, agentAhead: false, runningKind: "voice" };
    expect(speakQueueLineKey({ ...others, runningRunId: "mine" }, "mine")).toBeNull();
    expect(speakQueueLineKey({ ...others, runningRunId: "theirs" }, "mine")).toBe("other");
  });

  it("names the job ahead", () => {
    expect(speakQueueLineKey({ waiting: true, position: 1, agentAhead: false, runningKind: "video" }, "mine")).toBe("video");
    expect(speakQueueLineKey({ waiting: true, position: 1, agentAhead: false, runningKind: "music" }, "mine")).toBe("music");
    expect(speakQueueLineKey({ waiting: true, position: 2, agentAhead: true, runningKind: "voice" }, "mine")).toBe("other");
    expect(speakQueueLineKey({ waiting: true, position: 1, agentAhead: false, runningKind: null }, "mine")).toBe("other");
  });
});
