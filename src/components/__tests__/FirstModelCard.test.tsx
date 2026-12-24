import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { DownloadStatus } from "../../api";
import type { ModelAdvicePick } from "../../types";
import type { ModelFit } from "../../types/models";
import { FirstModelCard, type FirstModelRow } from "../studio/FirstModelCard";
import { termsPage } from "../studio/DownloadFailure";

const fit = (status: ModelFit["status"], over: Partial<ModelFit> = {}) =>
  ({ status, needGb: 9, usableGb: 12, headroomPct: null, reason: "", basis: "measured", ...over }) as ModelFit;
const pick = (over: Partial<ModelAdvicePick> = {}) =>
  ({ job: "pictures", pick: "best", id: "m", name: "First Model", reason: "", thin: false, tight: false, installed: false, gated: false, ...over }) as ModelAdvicePick;
const licence = (gated: boolean, url: string) => ({ id: "l", name: "Its Licence", commercial: "yes" as const, gated, summary: "", url });
const row = (over: Partial<FirstModelRow> = {}): FirstModelRow => ({ id: "m", name: "First Model", repo: "maker/m", sizeGb: 8, fit: fit("fits"), advice: [pick()], ...over });
const card = (item: FirstModelRow, download?: Partial<DownloadStatus>) => renderToStaticMarkup(
  <FirstModelCard
    kind="video" rows={[item]} jobs={["pictures"]} selected={item} onDownload={vi.fn()} onOpenModels={vi.fn()} onOpenExternalUrl={vi.fn()} onOpenSettings={vi.fn()}
    download={() => (download ? { repo: "maker/m", state: "failed", progress: 0, downloadedGb: 0, totalGb: null, error: null, ...download } as DownloadStatus : undefined)}
  />,
);
const buttons = (html: string) => [...html.matchAll(/<button[^>]*>([^<]*)<\/button>/g)].map((found) => found[1]);
const ASKS = "This model is gated: accept the terms on Hugging Face, then download here with your token (Settings &gt; Providers).";

describe("what the card of a Studio without a model says before the download", () => {
  it("has one button for a model that asks for nothing", () => {
    const html = card(row());
    expect(html).toContain("Your first video model: First Model · 8 GB");
    expect(html).not.toContain("gated");
    expect(html).not.toContain("slowly");
    expect(buttons(html)).toEqual(["Download model", "Other models"]);
  });

  it("names the size of the whole download, with the engine it brings", () => {
    const engineMissing = { engine: "mflux", name: "mflux", installable: true, noBuild: false, downloadGb: 1.3, message: "" };
    expect(card(row({ sizeGb: 2, downloadGb: 28.4 }))).toContain("First Model · 28.4 GB");
    expect(card(row({ sizeGb: 2, downloadGb: 28.4, engineMissing }))).toContain("First Model · 29.7 GB");
  });

  it("names the terms and the token a gated model asks for, with the way to the page", () => {
    for (const gated of [row({ advice: [pick({ gated: true })] }), row({ advice: [], licence: licence(true, "https://example.org/licence") })]) {
      const html = card(gated);
      expect(html).toContain(ASKS);
      expect(buttons(html)).toEqual(["Download model", "Open on Hugging Face", "Other models"]);
    }
  });

  it("says that the model is slow on a computer without a graphics card, tight or not", () => {
    const slow = "It works without a graphics card, but slowly.";
    expect(card(row({ fit: fit("tight", { onProcessor: true }), advice: [pick({ tight: true, slow: true })] }))).toContain(slow);
    expect(card(row({ fit: fit("fits", { onProcessor: true }) }))).toContain(slow);
  });
});

describe("a download that did not finish, on the card", () => {
  it("gives the backend's reason and Try again", () => {
    const html = card(row(), { error: "Error: The connection was lost." });
    expect(html).toMatch(/role="alert".*Download failed.*The connection was lost\./);
    expect(html).not.toContain("Error: The");
    expect(buttons(html)).toEqual(["Try again", "Other models"]);
  });

  it("gives the way to the terms and to the token when Hugging Face refused", () => {
    const gated = row({ advice: [pick({ gated: true })] });
    for (const error of ["Hugging Face refused access to maker/m. If the repo is gated or private, make sure your account has access.", "Error: maker/m is gated on Hugging Face. Accept its licence.", "Cannot access gated repo"]) {
      const html = card(gated, { error });
      expect(html).toContain("First Model is gated on Hugging Face. Your account or token is not approved for it yet.");
      expect(html).not.toContain(ASKS); // said once
      expect(buttons(html)).toEqual(["Hugging Face", "Settings", "Try again", "Other models"]);
    }
  });

  it("does not call a model gated that is not: the token may be the reason", () => {
    const html = card(row(), { error: "Hugging Face refused access to maker/m." });
    expect(html).toContain("Hugging Face refused access to maker/m.");
    expect(html).not.toContain("is gated on");
  });

  it("offers to go on with a paused one", () => {
    const html = card(row(), { state: "cancelled" });
    expect(html).toContain("First Model is partially downloaded.");
    expect(html).not.toContain('role="alert"');
    expect(buttons(html)).toEqual(["Resume", "Other models"]);
  });
});

describe("the page where a gated model's terms are accepted", () => {
  const open = { repo: "maker/m", licence: licence(false, "https://huggingface.co/up/original") };
  it("is the model's own repo, or the original a stable-diffusion.cpp build takes a part from", () => {
    const upstream = licence(true, "https://huggingface.co/up/original");
    expect(termsPage(open)).toBeNull();
    expect(termsPage({ repo: "maker/m", licence: { ...licence(true, "https://example.org/licence"), acceptInApp: true } })).toBeNull();
    expect(termsPage({ repo: "maker/m", gated: true })).toBe("https://huggingface.co/maker/m");
    expect(termsPage({ repo: "maker/base", engine: "mflux", licence: upstream })).toBe("https://huggingface.co/maker/base");
    expect(termsPage({ repo: "converter/m-gguf", engine: "sdcpp", licence: upstream })).toBe("https://huggingface.co/up/original");
    expect(termsPage({ repo: "maker/m", engine: "sdcpp", licence: licence(true, "https://example.org/licence") })).toBe("https://huggingface.co/maker/m");
  });
});
