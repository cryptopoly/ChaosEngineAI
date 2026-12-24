import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { StartHereCard, startHereAreas } from "../StartHereCard";
import { FirstModelOffer, type FirstModelOfferProps } from "../FirstModelOffer";
import { firstRunPick, quickTryPick, type FirstRunPick } from "../chatPick";
import type { DownloadStatus } from "../../../api";
import type { ModelAdvicePick } from "../../../types/advice";
import type { ChatPick } from "../../../types";

const ADVICE: ModelAdvicePick = {
  job: "film-lead", pick: "best", id: "ggml-org/Qwen4-35B-A3B-GGUF", name: "Qwen4 35B A3B GGUF", reason: "r",
  thin: false, tight: false, installed: false, gated: false, sizeGb: 32.9,
};
const PICK: FirstRunPick = {
  id: "ggml-org/Qwen4-35B-A3B-GGUF", name: "Qwen4 35B A3B GGUF", repo: "ggml-org/Qwen4-35B-A3B-GGUF", sizeGb: 32.9, fit: "fits", ranked: true,
};
const DOWNLOAD: DownloadStatus = { repo: PICK.repo, state: "downloading", progress: 0.42, downloadedGb: 13.8, totalGb: 32.9, error: null };

const offer = (over: Partial<FirstModelOfferProps> = {}) =>
  renderToStaticMarkup(
    <FirstModelOffer pick={PICK} primary onGet={() => undefined} onOpen={() => undefined} onRetry={() => undefined} {...over} />,
  );

describe("StartHereCard", () => {
  it("without a first model, says a model is needed first and links every area's Models page, naming no model", () => {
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

  it("names no music where neither music nor sounds can run (FS-19)", () => {
    const markup = renderToStaticMarkup(<StartHereCard onOpenModels={() => undefined} musicEnabled={false} />);
    expect(markup).toContain("To use Chat, Images, Video or Voice, first download a model");
    expect(markup).not.toMatch(/music/i);
  });

  it("puts the first model above the area links, which stay secondary", () => {
    const markup = renderToStaticMarkup(
      <StartHereCard onOpenModels={() => undefined} musicEnabled firstModel={<i>first</i>} />,
    );
    expect(markup.match(/class="secondary-button"/g)).toHaveLength(5);
    expect(markup.indexOf("<i>first</i>")).toBeGreaterThan(0);
    expect(markup.indexOf("<i>first</i>")).toBeLessThan(markup.indexOf("start-here-links"));
  });
});

describe("FirstModelOffer", () => {
  it("is one button with the word the list uses, the size and the fit", () => {
    const markup = offer();
    expect(markup).toMatch(/<button class="primary-button"[^>]*>Get Qwen4 35B A3B GGUF<\/button>/);
    expect(markup).toContain(">Recommended to start with</span>");
    expect(markup).toContain("The chat model ranked best for this computer. About 32.9 GB to download. Fits this computer.");
  });

  it("says when little memory is left, and when a part stays beside the graphics card (FS-06)", () => {
    expect(offer({ pick: { ...PICK, fit: "tight" } })).toContain("Runs on this computer with little memory to spare.");
    expect(offer({ pick: { ...PICK, fit: "partly" } })).toContain(
      "Part of it stays in normal memory beside the graphics card, so replies are slower.",
    );
  });

  it("has a sentence of its own for a model that is not from the ranking, and for the small one (FS-05, FS-07)", () => {
    const suits = offer({ pick: { ...PICK, ranked: false, sizeGb: 2.8 } });
    expect(suits).toContain("A chat model that runs well on this computer. About 2.8 GB to download.");
    expect(suits).not.toContain("ranked best");
    const small = offer({ pick: { ...PICK, name: "LFM3 1.7B", ranked: false, sizeGb: 1.1 }, quickTry: true, primary: false });
    expect(small).toMatch(/<button class="secondary-button"[^>]*>Get LFM3 1.7B<\/button>/);
    expect(small).toContain(">For a quick try</span>");
    expect(small).not.toContain("Recommended to start with");
  });

  it("shows how far the download is, and its button leads to the row (FS-04)", () => {
    const markup = offer({ download: DOWNLOAD });
    expect(markup).toContain("Downloading Qwen4 35B A3B GGUF: see it in Chat models");
    expect(markup).toContain("Downloading 42%");
    expect(markup).toContain("13.8 / 32.9 GB");
  });

  it("keeps the Get button for a paused download, with how far it got", () => {
    const markup = offer({ download: { ...DOWNLOAD, state: "cancelled" } });
    expect(markup).toContain(">Get Qwen4 35B A3B GGUF</button>");
    expect(markup).toContain("Paused 42%");
  });

  it("tells a failure with its reason and offers to try again (FS-04)", () => {
    const markup = offer({ download: { ...DOWNLOAD, state: "failed", error: "Error: Check your internet connection." } });
    expect(markup).toContain(">Try again: Qwen4 35B A3B GGUF</button>");
    expect(markup).toMatch(/role="alert">The download did not finish\. Check your internet connection\.<\/p>/);
    expect(markup).not.toContain("progressbar");
  });
});

const FIT = { status: "fits", needGb: 3.4, usableGb: 5.3, headroomPct: 36, reason: "r", basis: "estimated" };
const BEST_FIT = {
  variantId: "Nanbeige/Nanbeige4.3-3B-GGUF", familyId: "nanbeige", name: "Nanbeige4.3 3B GGUF", repo: "Nanbeige/Nanbeige4.3-3B-GGUF",
  sizeGb: 2.8, fit: FIT,
} as unknown as ChatPick;

describe("firstRunPick", () => {
  const ranked = (fit: object = FIT, over: Partial<ModelAdvicePick> = {}) => [
    { variants: [{ id: "plain", repo: "a/plain", advice: [] }] },
    { variants: [{ id: PICK.id, repo: PICK.repo, fit, advice: [{ ...ADVICE, pick: "faster" as const }, { ...ADVICE, ...over }] }] },
  ];

  it("takes the row the catalogue's ranked chat advice marks best, whatever fits best (D0292)", () => {
    expect(firstRunPick(ranked() as never, BEST_FIT)).toEqual(PICK);
  });

  it("knows a tight fit, and a model that stays partly in normal memory", () => {
    expect(firstRunPick(ranked(FIT, { tight: true }) as never)?.fit).toBe("tight");
    const offload = { ...FIT, status: "tight", offload: { gpuGb: 7.4, ramGb: 13.8 } };
    expect(firstRunPick(ranked(offload, { tight: true }) as never)?.fit).toBe("partly");
  });

  it("takes the best fit of this computer when no ranked model runs here (FS-05)", () => {
    const none = [{ variants: [{ id: "plain", repo: "a/plain" }] }] as never;
    expect(firstRunPick(none, BEST_FIT)).toEqual({
      id: "Nanbeige/Nanbeige4.3-3B-GGUF", name: "Nanbeige4.3 3B GGUF", repo: "Nanbeige/Nanbeige4.3-3B-GGUF", sizeGb: 2.8, fit: "fits", ranked: false,
    });
    expect(firstRunPick(none)).toBeNull();
    expect(firstRunPick([], null)).toBeNull();
  });
});

describe("quickTryPick", () => {
  it("is the marked small row that fits this computer", () => {
    const row = (id: string, status: string, quickTry?: boolean) => ({ id, name: id, repo: `r/${id}`, sizeGb: 1, quickTry, fit: { ...FIT, status } });
    const families = [{ variants: [row("other", "fits"), row("mlx", "unknown", true), row("gguf", "fits", true)] }] as never;
    expect(quickTryPick(families)?.id).toBe("gguf");
    expect(quickTryPick([{ variants: [row("mlx", "wont-fit", true)] }] as never)).toBeNull();
  });
});
