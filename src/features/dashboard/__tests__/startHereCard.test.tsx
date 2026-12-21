import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { StartHereCard, startHereAreas } from "../StartHereCard";
import { firstRunPick, type FirstRunPick } from "../chatPick";
import type { ModelAdvicePick } from "../../../types/advice";

const ADVICE: ModelAdvicePick = {
  job: "film-lead", pick: "best", id: "ggml-org/Qwen4-35B-A3B-GGUF", name: "Qwen4 35B A3B GGUF", reason: "r",
  thin: false, tight: false, installed: false, gated: false, sizeGb: 32.9,
};
const PICK: FirstRunPick = { pick: ADVICE, repo: "ggml-org/Qwen4-35B-A3B-GGUF" };

describe("StartHereCard", () => {
  it("without a ranked pick, says a model is needed first and links every area's Models page, naming no model", () => {
    const markup = renderToStaticMarkup(<StartHereCard onOpenModels={() => undefined} musicEnabled />);
    expect(markup).toContain("Start here");
    expect(markup).toContain("To use Chat, Images, Video, Voice or Music and Audio, first download a model");
    const buttons = markup.match(/<button[^>]*>[^<]*<\/button>/g) ?? [];
    expect(buttons.map((b) => b.replace(/<[^>]+>/g, ""))).toEqual([
      "Chat models", "Image models", "Video models", "Voice models", "Music and audio models",
    ]);
    expect(markup).not.toMatch(/recommended|best fit|download \(/i);
  });

  it("leaves Music and Audio out when the home studio is off", () => {
    expect(startHereAreas(false)).toEqual(["chat", "image", "video", "voice"]);
    expect(startHereAreas(true)).toEqual(["chat", "image", "video", "voice", "music"]);
    const markup = renderToStaticMarkup(<StartHereCard onOpenModels={() => undefined} musicEnabled={false} />);
    expect(markup).not.toContain("Music and audio models");
  });

  it("shows no buttons without a way to open the Models pages", () => {
    expect(renderToStaticMarkup(<StartHereCard />)).not.toContain("<button");
  });

  it("makes the ranked chat pick the one primary button, with its size and fit, and the area links secondary", () => {
    const markup = renderToStaticMarkup(
      <StartHereCard onOpenModels={() => undefined} onGetPick={() => undefined} pick={PICK} musicEnabled />,
    );
    expect(markup.match(/class="primary-button"/g)).toHaveLength(1);
    expect(markup).toMatch(/<button class="primary-button"[^>]*>Get Qwen4 35B A3B GGUF<\/button>/);
    expect(markup).toContain("About 32.9 GB to download. Fits this computer.");
    expect(markup.match(/class="secondary-button"/g)).toHaveLength(5);
    expect(markup.indexOf("start-here-pick")).toBeLessThan(markup.indexOf("start-here-links"));
  });

  it("says when the pick is a tight fit, and points at Chat models while it downloads", () => {
    const tight = renderToStaticMarkup(
      <StartHereCard onOpenModels={() => undefined} onGetPick={() => undefined} pick={{ ...PICK, pick: { ...ADVICE, tight: true } }} />,
    );
    expect(tight).toContain("Runs on this computer with little memory to spare.");
    const busy = renderToStaticMarkup(
      <StartHereCard onOpenModels={() => undefined} onGetPick={() => undefined} pick={PICK} pickDownloading />,
    );
    expect(busy).toContain("Downloading Qwen4 35B A3B GGUF: see it in Chat models");
  });
});

describe("firstRunPick", () => {
  it("takes the row the catalogue's ranked chat advice marks best, with its repository", () => {
    const families = [
      { variants: [{ repo: "a/plain", advice: [] }] },
      { variants: [{ repo: "ggml-org/Qwen4-35B-A3B-GGUF", advice: [{ ...ADVICE, pick: "faster" as const }, ADVICE] }] },
    ];
    expect(firstRunPick(families as never)).toEqual({ pick: ADVICE, repo: "ggml-org/Qwen4-35B-A3B-GGUF" });
  });

  it("is null when no ranked chat model runs on this computer", () => {
    expect(firstRunPick([{ variants: [{ repo: "a/plain" }] }] as never)).toBeNull();
    expect(firstRunPick([])).toBeNull();
  });
});
