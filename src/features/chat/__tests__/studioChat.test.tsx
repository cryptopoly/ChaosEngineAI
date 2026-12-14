import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { StudioPlan, ToolCallInfo } from "../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

const decideStudioPlan = vi.fn().mockResolvedValue(undefined);
vi.mock("../../../api", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../../../api")>()),
  decideStudioPlan: (...args: unknown[]) => decideStudioPlan(...args),
}));

vi.mock("../../voice/ComposerMicButton", () => ({ ComposerMicButton: () => null }));

import { generateChatStream } from "../../../api";
import { ChatComposer, type ChatComposerProps } from "../ChatComposer";
import { ChatComposerSettings, chatSettingsChanged, type ChatComposerSettingsProps } from "../ChatComposerSettings";
import { StudioJobCard } from "../StudioJobCard";
import { StudioPlanCard } from "../StudioPlanCard";
import {
  isFinished,
  jobPercent,
  libraryTab,
  mediaKind,
  expertOverrides,
  planDecision,
  readStudioAutoApprove,
  readStudioToolsEnabled,
  studioJobId,
  submitPlanDecision,
  upsertPlan,
  upsertToolCall,
  writeStudioAutoApprove,
  writeStudioToolsEnabled,
  AUTO_APPROVE_HOURS,
} from "../studioChat";

function plan(over: Partial<StudioPlan> = {}): StudioPlan {
  return {
    planId: "plan-1",
    sessionId: "s1",
    items: [
      { callId: "c1", tool: "generate_image", kind: "image", prompt: "Rose poster", model: "FLUX.1-schnell", size: "1024x1536", estimatedSeconds: 40, peakGb: 12 },
      { callId: "c2", tool: "generate_image", kind: "image", prompt: "Tulip poster", model: "FLUX.1-schnell", size: "1024x1536", estimatedSeconds: 40, peakGb: 12 },
    ],
    memory: { chatModel: "Qwen3.8-27B", freeGb: 30, level: "ok", advice: null },
    status: "pending",
    ...over,
  };
}

function toolCall(over: Partial<ToolCallInfo> = {}): ToolCallInfo {
  return { id: "c1", name: "generate_image", arguments: { prompt: "Rose" }, result: "{}", elapsed: 0.1, renderAs: "studio", data: { jobId: "job-1" }, ...over };
}

function memoryStorage() {
  const store = new Map<string, string>();
  return {
    getItem: (k: string) => store.get(k) ?? null,
    setItem: (k: string, v: string) => void store.set(k, v),
    removeItem: (k: string) => void store.delete(k),
    key: (i: number) => [...store.keys()][i] ?? null,
    get length() {
      return store.size;
    },
  };
}

beforeEach(() => {
  vi.stubGlobal("window", { localStorage: memoryStorage(), sessionStorage: memoryStorage(), dispatchEvent: () => true });
  decideStudioPlan.mockClear();
});

afterEach(() => {
  vi.unstubAllGlobals();
});

function composer(over: Partial<ChatComposerProps> = {}) {
  const noop = () => undefined;
  const props = {
    draftMessage: "", pendingImages: [], loadedModelRef: "m", loadedModelCapabilities: null, thinkingMode: "off",
    reasoningEffort: "medium", enableTools: false, chatBusySessionId: null, activeChat: undefined, warmModels: [],
    oneTurnOverride: null, onOneTurnOverrideChange: noop, launchSettings: { temperature: 0.7, cacheStrategy: "native", cacheBits: 0 },
    temperatureOverride: null, samplerOverrides: {}, kvStrategyOverride: null, onKvStrategyOverrideChange: noop,
    availableCacheStrategies: [], showSlashMenu: false, slashMatches: [], slashIndex: 0, setSlashIndex: noop,
    onDraftMessageChange: noop, onPendingImagesChange: noop, onSendMessage: noop, onCancelGeneration: noop, onClearDraft: noop,
    onChatFileDrop: noop, onToggleTools: noop, onSetError: noop, onTemperatureOverrideChange: noop, onSamplerOverridesChange: noop,
    runSlashCommand: noop, handleEffortOff: noop, handleEffortChange: noop, onToggleStudioTools: noop,
    ...over,
  } as unknown as ChatComposerProps;
  return renderToStaticMarkup(<ChatComposer {...props} />);
}

// D0177: the switch sits in the composer's Settings popover, rendered open here.
function settings(over: Partial<ChatComposerSettingsProps> = {}) {
  const noop = () => undefined;
  const props: ChatComposerSettingsProps = {
    sessionId: undefined, disabled: false, showTools: true, enableTools: false, onToggleTools: noop, studioTools: false,
    onToggleStudioTools: noop, defaultTemperature: 0.7, temperatureOverride: null, onTemperatureOverrideChange: noop,
    samplerOverrides: {}, onSamplerOverridesChange: noop, kvStrategyOverride: null, onKvStrategyOverrideChange: noop,
    defaultCacheStrategy: "native", defaultCacheBits: 0, availableCacheStrategies: [], defaultOpen: true,
    ...over,
  };
  return renderToStaticMarkup(<ChatComposerSettings {...props} />);
}

describe("Studio switch in the composer's Settings", () => {
  it("shows off by default and on when set", () => {
    const off = settings();
    expect(off).toContain('role="switch"');
    expect(off).toContain('aria-checked="false"');
    expect(off).toContain(">Studio<");
    const on = settings({ studioTools: true });
    expect(on).toContain('aria-checked="true"');
    expect(on).toContain("Studio ON");
  });

  it("is hidden for a model without tool support", () => {
    expect(settings({ showTools: false })).not.toContain('role="switch"');
  });

  it("is reached through one Settings button in the composer row, closed at first", () => {
    const html = composer();
    expect(html).toContain("chat-settings__button");
    expect(html).not.toContain('role="switch"');
    expect(html).not.toContain("chat-settings__changed");
  });
});

describe("the Settings button's changed count", () => {
  it("counts each value that differs from the default", () => {
    const base = {
      enableTools: false, studioTools: false, skillsOn: false, temperatureOverride: null, samplerOverrides: {},
      kvStrategyOverride: null,
    };
    expect(chatSettingsChanged(base)).toBe(0);
    expect(chatSettingsChanged({
      ...base, enableTools: true, studioTools: true, temperatureOverride: 0.2,
      samplerOverrides: { topP: 0.9, topK: 40, jsonSchemaText: "  " },
      kvStrategyOverride: { strategy: "turboquant", bits: 3 },
    })).toBe(6);
  });

  it("shows on the button", () => {
    expect(composer({ studioTools: true, temperatureOverride: 0.2 })).toContain("2 changed");
    expect(settings({ studioTools: true, defaultOpen: false })).toContain("1 changed");
  });

  it("holds Temperature, Samplers and KV cache as closed groups", () => {
    const html = settings({ temperatureOverride: 0.2 });
    for (const id of ["chat-temperature", "chat-samplers", "chat-kv"]) expect(html).toContain(`disclosure-${id}`);
    expect(html).not.toContain("<details open");
    expect(html).toContain("disclosure__reset");
  });
});

describe("Studio switch storage", () => {
  it("is off by default and remembered when turned on", () => {
    expect(readStudioToolsEnabled()).toBe(false);
    writeStudioToolsEnabled(true);
    expect(readStudioToolsEnabled()).toBe(true);
    writeStudioToolsEnabled(false);
    expect(readStudioToolsEnabled()).toBe(false);
  });

  it("does not break when storage is blocked", () => {
    vi.stubGlobal("window", {});
    expect(readStudioToolsEnabled()).toBe(false);
    expect(() => writeStudioToolsEnabled(true)).not.toThrow();
  });
});

describe("plan decisions", () => {
  it("approve all, approve this, deny and edit build the right bodies", () => {
    expect(planDecision(plan(), { type: "approveAll" }, false)).toEqual({ decisions: { c1: "approve", c2: "approve" }, edit: false, alwaysAllow: false });
    expect(planDecision(plan(), { type: "approveOne", callId: "c2" }, false).decisions).toEqual({ c1: "deny", c2: "approve" });
    expect(planDecision(plan(), { type: "deny" }, true)).toEqual({ decisions: { c1: "deny", c2: "deny" }, edit: false, alwaysAllow: false });
    expect(planDecision(plan(), { type: "edit" }, false)).toEqual({ decisions: { c1: "deny", c2: "deny" }, edit: true, alwaysAllow: false });
  });

  it("approve sends the click and remembers Always allow for this chat only", async () => {
    await submitPlanDecision(plan(), { type: "approveAll" }, true, "s1");
    expect(decideStudioPlan).toHaveBeenCalledWith("plan-1", { decisions: { c1: "approve", c2: "approve" }, edit: false, alwaysAllow: true });
    expect(readStudioAutoApprove("s1")).toBe(true);
    expect(readStudioAutoApprove("s2")).toBe(false);
  });

  it("Always allow expires after the set hours and when the Studio switch goes off", () => {
    const start = 1_000_000;
    writeStudioAutoApprove("s1", true, start);
    expect(readStudioAutoApprove("s1", start + 60_000)).toBe(true);
    expect(readStudioAutoApprove("s1", start + (AUTO_APPROVE_HOURS * 3600_000) + 1)).toBe(false);
    expect(readStudioAutoApprove("s1", start + 60_000)).toBe(false);  // the expired entry was removed
    writeStudioAutoApprove("s1", true);
    writeStudioAutoApprove("s2", true);
    writeStudioToolsEnabled(false);
    expect(readStudioAutoApprove("s1")).toBe(false);
    expect(readStudioAutoApprove("s2")).toBe(false);
    writeStudioAutoApprove("s3", true);
    writeStudioAutoApprove("s3", false);
    expect(readStudioAutoApprove("s3")).toBe(false);
  });

  it("deny never turns Always allow on, and a failed send is reported", async () => {
    await submitPlanDecision(plan(), { type: "deny" }, true, "s1");
    expect(readStudioAutoApprove("s1")).toBe(false);
    decideStudioPlan.mockRejectedValueOnce(new Error("This plan is no longer waiting"));
    await expect(submitPlanDecision(plan(), { type: "approveAll" }, false, "s1")).rejects.toThrow("no longer waiting");
  });

  it("upserts plans and tool calls by id", () => {
    const pending = upsertPlan(undefined, plan());
    const resolved = upsertPlan(pending, plan({ status: "decided", decisions: { c1: "approve", c2: "deny" } }));
    expect(resolved).toHaveLength(1);
    expect(resolved[0].status).toBe("decided");
    expect(upsertToolCall([toolCall()], toolCall({ result: "new" }))).toEqual([toolCall({ result: "new" })]);
    expect(upsertToolCall([toolCall()], toolCall({ id: "c2" }))).toHaveLength(2);
  });
});

describe("quality tiers on the plan card (FU-241)", () => {
  const options = {
    draft: { size: "384x256", estimatedSeconds: 12 },
    standard: { size: "768x512", estimatedSeconds: 55 },
    final: { size: "1152x768", estimatedSeconds: 179 },
  };
  const clip = plan({
    items: [{ callId: "c1", tool: "generate_video", kind: "video", prompt: "Waves", size: "768x512", estimatedSeconds: 55,
      tier: "standard", tierOptions: options, qualityNotes: ["Standard quality: size 1280x720 brought to 768x512."] }],
  });

  it("shows three tier buttons with size and time, the chosen one marked, and the keep box", () => {
    const html = renderToStaticMarkup(<StudioPlanCard plan={clip} sessionId="s1" />);
    expect(html).toContain('role="radiogroup"');
    for (const text of ["Draft", "Standard", "Final", "384x256 · 12 s", "1152x768 · 3 min", "Use for the rest of this chat"]) {
      expect(html).toContain(text);
    }
    expect(html).toMatch(/aria-checked="true"[^>]*>\s*<strong>Standard/);
    expect(html).toContain("size 1280x720 brought to 768x512");
  });

  it("lists the Expert settings for a clip (with fps) and for an image (without)", () => {
    const html = renderToStaticMarkup(<StudioPlanCard plan={clip} sessionId="s1" />);
    for (const text of ["Expert settings", "Width", "Height", "Steps", "Seed", "fps"]) expect(html).toContain(text);
    const image = plan({ items: [{ ...clip.items[0], tool: "generate_image", kind: "image" }] });
    expect(renderToStaticMarkup(<StudioPlanCard plan={image} sessionId="s1" />)).not.toContain("<span>fps</span>");
  });

  it("turns the typed boxes into numbers and drops blanks; an approved call carries them, a declined one does not", () => {
    expect(expertOverrides({ width: "1280", height: "704", steps: " ", seed: "7", model: "m1" }))
      .toEqual({ width: 1280, height: 704, seed: 7, model: "m1" });
    const two = plan({ items: [clip.items[0], { ...clip.items[0], callId: "c2" }] });
    const body = planDecision(two, { type: "approveOne", callId: "c1" }, false, undefined,
      { c1: { width: 1280, height: 704 }, c2: { width: 64, height: 64 } });
    expect(body.overrides).toEqual({ c1: { width: 1280, height: 704 } });
    expect(planDecision(two, { type: "edit" }, false, undefined, { c1: { width: 1 } }).overrides).toBeUndefined();
  });

  it("has no tier row for a plan without single renders", () => {
    const html = renderToStaticMarkup(<StudioPlanCard plan={plan()} sessionId="s1" />);
    expect(html).not.toContain("radiogroup");
    expect(html).not.toContain("Use for the rest of this chat");
  });

  it("the decision carries the tier and keep, only when something is approved", () => {
    expect(planDecision(clip, { type: "approveAll" }, false, { tier: "draft", keep: true }))
      .toEqual({ decisions: { c1: "approve" }, edit: false, alwaysAllow: false, tier: "draft", keepTier: true });
    expect(planDecision(clip, { type: "approveAll" }, false, { tier: "final", keep: false }).keepTier).toBeUndefined();
    expect(planDecision(clip, { type: "deny" }, false, { tier: "draft", keep: true }).tier).toBeUndefined();
    expect(planDecision(clip, { type: "edit" }, false, { tier: "draft", keep: true }).tier).toBeUndefined();
  });
});

describe("plan card states", () => {
  it("pending: lists what will be made with estimates and all four actions", () => {
    const html = renderToStaticMarkup(<StudioPlanCard plan={plan()} sessionId="s1" />);
    expect(html).toContain("Plan to approve");
    expect(html).toContain("Rose poster");
    expect(html).toContain("1024x1536");
    expect(html).toContain("about 40 s");
    expect(html).toContain("about 12 GB");
    expect(html).toContain("Qwen3.8-27B stays loaded: about 30 GB free.");
    for (const label of ["Approve all", "Approve this", "Deny", "Edit by chat", "Always allow renders in this chat"]) {
      expect(html).toContain(label);
    }
    expect(html).not.toContain("checked");
  });

  it("each Approve this has its own accessible name", () => {
    const html = renderToStaticMarkup(<StudioPlanCard plan={plan()} sessionId="s1" />);
    expect(html).toContain('aria-label="Approve only this Image: Rose poster"');
    expect(html).toContain('aria-label="Approve only this Image: Tulip poster"');
  });

  it("shows input images, takes, frames, steps, shot counts and the full prompt toggle", () => {
    const html = renderToStaticMarkup(<StudioPlanCard plan={plan({
      items: [
        { callId: "c1", tool: "generate_video", kind: "video", prompt: "Pan", promptFull: "Pan across the shop", inputs: ["id.jpg"], frames: 121, steps: 30, estimatedSeconds: 200, estimateAtRecommended: true },
        { callId: "c2", tool: "make_music", kind: "music", prompt: "Jingle", variations: 4 },
        { callId: "c3", tool: "storyboard_generate", kind: "storyboard", prompt: "p1", shots: 6, force: true },
      ],
    })} sessionId="s1" />);
    for (const text of ["input images: id.jpg", "121 frames", "30 steps", "4 takes", "6 shots", "includes locked shots", "at the recommended size", ">more<", ">Storyboard<"]) {
      expect(html).toContain(text);
    }
  });

  it("a storyboard generate lists time per shot and the total with the run bar's words", () => {
    const html = renderToStaticMarkup(<StudioPlanCard plan={plan({
      items: [{
        callId: "c1", tool: "storyboard_generate", kind: "storyboard", prompt: "", shots: 2,
        estimate: {
          seconds: 150, basis: "estimated", missing: ["No video model is installed."],
          shots: [{ id: "s1", title: "Customer enters", still: 15, clip: 60 }, { id: "s2", title: "", still: 15, clip: null }],
          moreShots: 3,
        },
      }],
    })} sessionId="s1" />);
    for (const text of ["Time per shot", "Customer enters", "still: About 15 s", "clip: About 1 min", "Shot 2", "clip: time unknown",
      "and 3 more", "Total", "About 2 min 30 s", ">Estimated<", "No video model is installed."]) {
      expect(html).toContain(text);
    }
    const measured = renderToStaticMarkup(<StudioPlanCard plan={plan({
      items: [{ callId: "c1", tool: "storyboard_generate", kind: "storyboard", prompt: "",
        estimate: { seconds: null, basis: "measured", missing: [], shots: [{ id: "s1", title: "a", still: 20 }] } }],
    })} sessionId="s1" />);
    expect(measured).toContain(">Measured<");
    expect(measured).toContain("Time: unknown until the first run");
    expect(measured).not.toContain("clip:");
  });

  it("one item: Approve, no per-row button", () => {
    const html = renderToStaticMarkup(<StudioPlanCard plan={plan({ items: plan().items.slice(0, 1) })} sessionId="s1" />);
    expect(html).toContain(">Approve<");
    expect(html).not.toContain("Approve this");
  });

  it("decided: shows the outcome per row and no buttons", () => {
    const html = renderToStaticMarkup(<StudioPlanCard plan={plan({ status: "decided", decisions: { c1: "approve", c2: "deny" } })} sessionId="s1" />);
    expect(html).toContain("Approved 1 of 2.");
    expect(html).toContain("Declined");
    expect(html).not.toContain("Approve all");
  });

  it("edit and unanswered say nothing was made", () => {
    expect(renderToStaticMarkup(<StudioPlanCard plan={plan({ status: "edit" })} sessionId="s1" />)).toContain("You asked to change the plan");
    expect(renderToStaticMarkup(<StudioPlanCard plan={plan({ status: "unanswered" })} sessionId="s1" />)).toContain("Not answered");
  });

  it("is calm when the chat model will be unloaded for the render (B1462)", () => {
    const html = renderToStaticMarkup(
      <StudioPlanCard plan={plan({ memory: { chatModel: "Qwen", freeGb: 14, level: "ok", advice: null, chatUnloads: true } })} sessionId="s1" />,
    );
    expect(html).toContain("The chat model is unloaded while this renders and loaded again afterwards.");
    expect(html).not.toContain("stays loaded");
    expect(html).not.toContain('role="alert"');
    expect(html).toContain("studio-plan-card__memory--ok");
  });

  it("a risky memory note is an alert", () => {
    const html = renderToStaticMarkup(
      <StudioPlanCard plan={plan({ memory: { chatModel: "Qwen", freeGb: 4, level: "risky", advice: "Estimated peak 70 GB." } })} sessionId="s1" />,
    );
    expect(html).toContain('role="alert"');
    expect(html).toContain("Estimated peak 70 GB.");
  });
});

describe("job cards", () => {
  it("only job-starting tools get a job card", () => {
    expect(studioJobId(toolCall())).toBe("job-1");
    expect(studioJobId(toolCall({ name: "wait_for_job" }))).toBeNull();
    expect(studioJobId(toolCall({ data: { declined: true } }))).toBeNull();
    expect(studioJobId(toolCall({ data: { error: "x" } }))).toBeNull();
  });

  it("declined calls render a declined card", () => {
    const html = renderToStaticMarkup(<StudioJobCard toolCall={toolCall({ data: { declined: true } })} />);
    expect(html).toContain("Declined. Nothing was made.");
  });

  it("a fresh job renders queued with a progress bar", () => {
    const html = renderToStaticMarkup(<StudioJobCard toolCall={toolCall()} />);
    expect(html).toContain('data-job-id="job-1"');
    expect(html).toContain("Queued");
    expect(html).toContain('role="progressbar"');
  });

  it("composer shows the auto-approve chip with Turn off only while it is on", () => {
    expect(composer({ studioTools: true, activeChat: { id: "s9" } as never })).not.toContain("Renders auto-approved");
    writeStudioAutoApprove("s9", true);
    const html = composer({ studioTools: true, activeChat: { id: "s9" } as never });
    expect(html).toContain("Renders auto-approved");
    expect(html).toContain("Turn off");
  });

  it("media kind, library tab, percent, finished", () => {
    expect(mediaKind({ kind: "image", output: { path: "/a.png" } })).toBe("image");
    expect(mediaKind({ kind: "voice", output: { path: "/a.wav" } })).toBe("audio");
    expect(mediaKind({ kind: "music", output: { tracks: [] } })).toBe("audio");
    expect(mediaKind({ kind: "video", output: undefined })).toBe("none");
    expect(libraryTab({ kind: "image" })).toBe("image-gallery");
    expect(libraryTab({ kind: "music" })).toBe("music-library");
    expect(libraryTab({ kind: "video" }, "storyboard_render")).toBe("storyboard");
    expect(jobPercent({ progress: { step: 3, totalSteps: 4 } })).toBe(75);
    expect(jobPercent({})).toBeNull();
    expect(isFinished({ state: "running" })).toBe(false);
    expect(isFinished({ state: "cancelled" })).toBe(true);
  });
});

describe("stream events", () => {
  it("passes plan, resolved plan and live tool results to the callbacks", async () => {
    vi.unstubAllGlobals();
    const events = [
      { studioPlan: plan() },
      { studioPlanResolved: plan({ status: "decided", decisions: { c1: "approve", c2: "deny" } }) },
      { toolCallResult: { id: "c1", name: "generate_image", arguments: { prompt: "Rose" }, result: "{}", elapsed: 0.2, renderAs: "studio", data: { jobId: "job-1" } } },
    ];
    const encoder = new TextEncoder();
    vi.stubGlobal("fetch", vi.fn().mockImplementation((url: string) => {
      if (url.includes("/api/auth/session")) return Promise.resolve(new Response(JSON.stringify({ apiToken: null }), { status: 200 }));
      return Promise.resolve(new Response(new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(encoder.encode(": keepalive\n\n"));
          for (const e of events) controller.enqueue(encoder.encode(`data: ${JSON.stringify(e)}\n`));
          controller.close();
        },
      }), { status: 200 }));
    }));
    const onStudioPlan = vi.fn();
    const onStudioPlanResolved = vi.fn();
    const onToolCallResult = vi.fn();
    await generateChatStream({ prompt: "go", studioTools: true } as never, {
      onToken: vi.fn(), onDone: vi.fn(), onError: vi.fn(), onStudioPlan, onStudioPlanResolved, onToolCallResult,
    });
    expect(onStudioPlan.mock.calls[0][0].planId).toBe("plan-1");
    expect(onStudioPlanResolved.mock.calls[0][0].decisions).toEqual({ c1: "approve", c2: "deny" });
    expect(onToolCallResult.mock.calls[0][0]).toMatchObject({ id: "c1", renderAs: "studio", data: { jobId: "job-1" } });
  });
});
