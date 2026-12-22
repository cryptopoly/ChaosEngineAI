import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { MFLUX_MISSING, SDCPP_INSTALLABLE } from "../../../components/models/__tests__/fixtures";
import { FilmAdviceContext, FilmModelAdvice, type AdvisedModel, type FilmAdvice } from "../FilmModelAdvice";
import type { ModelAdvicePick, PictureInput } from "../../../types";

const takes = (use: PictureInput["use"], count = 0): PictureInput => ({ use, count, endFrame: false, soundGuide: false });
const pick = (over: Partial<ModelAdvicePick>): ModelAdvicePick => ({
  job: "pictures-look", pick: "best", id: "klein", name: "Klein", reason: "Keeps a character's look from up to 4 pictures.",
  thin: true, tight: false, installed: true, sizeGb: 8.1, gated: false, seconds: 30, licence: null, ...over,
});

const advice: FilmAdvice = {
  image: [
    { id: "iris", name: "Iris", pictureInput: takes("none") },
    { id: "klein", name: "Klein", pictureInput: takes("look", 4), advice: [pick({}), pick({ job: "pictures", pick: "faster" })] },
    { id: "qwen", name: "Qwen", pictureInput: takes("redraw", 1), advice: [pick({ job: "pictures", id: "qwen", name: "Qwen", installed: false })] },
  ],
  video: [
    { id: "wan", name: "Wan", pictureInput: takes("none") },
    { id: "ltx", name: "LTX", pictureInput: takes("start", 2), advice: [pick({ job: "clip-from-picture", id: "ltx", name: "LTX", reason: "Starts from a picture." })] },
  ],
  onGet: () => undefined,
};

function render(props: Partial<Parameters<typeof FilmModelAdvice>[0]> & { kind: "image" | "video"; value: string | null }, films = advice) {
  return renderToStaticMarkup(
    <FilmAdviceContext.Provider value={films}>
      <FilmModelAdvice onPick={() => undefined} {...props} />
    </FilmAdviceContext.Provider>,
  );
}

describe("a film's model picker", () => {
  it("recommends the model that keeps a look for a film's pictures, cast or no cast yet", () => {
    for (const cast of [false, true]) {
      const html = render({ kind: "image", value: "iris", cast });
      expect(html).toContain("Recommended: Klein. Keeps a character&#x27;s look from up to 4 pictures.");
      expect(html).toContain(">Switch to Klein</button>");
      // Never the best model for single pictures from words, which is another job.
      expect(html).not.toContain("Qwen");
    }
    expect(render({ kind: "image", value: "iris" })).toContain("so the characters may look different in each shot");
    expect(render({ kind: "image", value: "iris", cast: true })).toContain("Iris cannot keep your cast&#x27;s look");
  });

  it("a model that only redraws one picture does not keep a look either", () => {
    expect(render({ kind: "image", value: "qwen" })).toContain("Qwen cannot keep a character&#x27;s look");
  });

  it("marks the chosen model when it is the recommended one, with no notice", () => {
    const html = render({ kind: "image", value: "klein" });
    expect(html).toContain('<span class="badge accent">Recommended</span>');
    expect(html).not.toContain("model-advice-notice");
  });

  it("clips: a words-only model gets the notice and the model that starts from a picture", () => {
    const html = render({ kind: "video", value: "wan" });
    expect(html).toContain("Wan cannot start a clip from a picture");
    expect(html).toContain(">Switch to LTX</button>");
  });

  it("with the notice elsewhere on the screen: the line, the recommended model and one button, no notice", () => {
    const html = render({ kind: "image", value: "iris", notice: false });
    expect(html).not.toContain("model-advice-notice");
    expect(html).toContain("Words only: cannot use your pictures");
    expect(html).toContain("Klein. Keeps a character&#x27;s look from up to 4 pictures.");
    expect(html.match(/<button/g)).toHaveLength(1);
    expect(html).toContain(">Switch to Klein</button>");
  });

  it("a model that waits for an engine the app can install says so, chosen or on Automatic (D0297)", () => {
    const waiting = (row: AdvisedModel): AdvisedModel => ({
      ...row, engineMissing: SDCPP_INSTALLABLE, advice: row.advice?.map((entry) => ({ ...entry, engineMissing: SDCPP_INSTALLABLE })),
    });
    const films = (over: Partial<FilmAdvice>) => ({ ...advice, ...over });
    const klein = films({ image: [advice.image[0], waiting(advice.image[1]), advice.image[2]] });
    expect(render({ kind: "image", value: "klein" }, klein)).toContain("This model runs on the stable-diffusion.cpp engine, which is not installed yet.");
    for (const automaticHint of [true, false]) {
      expect(render({ kind: "image", value: null, automaticHint }, klein)).toContain("Klein is the recommended model here. It runs on the stable-diffusion.cpp engine, which is not installed yet.");
    }
    expect(render({ kind: "image", value: "iris" }, films({ image: [waiting(advice.image[0]), advice.image[1]] }))).toContain("engine-missing");
    // Not on the disk: its download brings the engine, and the way to get it is on another picker line.
    const away = films({ image: [{ ...klein.image[1], advice: [pick({ installed: false, engineMissing: SDCPP_INSTALLABLE })] }] });
    expect(render({ kind: "image", value: null, automaticHint: false }, away)).toBe("");
    expect(render({ kind: "image", value: null })).not.toContain("engine-missing");
  });

  it("on Automatic a downloaded model that is not the recommended one and waits for its engine gets a quiet line", () => {
    const iris: AdvisedModel = { ...advice.image[0], availableLocally: true, engineMissing: SDCPP_INSTALLABLE };
    const automatic = (...image: AdvisedModel[]) => render({ kind: "image", value: null, automaticHint: false }, { ...advice, image });
    const html = automatic(iris, advice.image[1]);
    expect(html).toContain('class="muted-text engine-missing"');
    expect(html).toContain("Iris: This model runs on the stable-diffusion.cpp engine, which is not installed yet.");
    expect(html).not.toContain("callout");
    for (const quiet of [
      { ...iris, availableLocally: false }, { ...iris, engineMissing: null }, { ...iris, engineMissing: MFLUX_MISSING },
      { ...iris, fit: { status: "wont-fit" } }, // the engine would not help
    ]) expect(automatic(quiet, advice.image[1])).toBe("");
    // The recommended model waits for the same engine: it says it, once.
    const klein = { ...advice.image[1], advice: [pick({ engineMissing: SDCPP_INSTALLABLE })] };
    expect(automatic(iris, klein).match(/engine-missing/g)).toHaveLength(1);
    expect(automatic(iris, klein)).toContain("Klein is the recommended model here.");
    // Another engine's: this one's line stays, below it.
    expect(automatic(iris, { ...advice.image[1], advice: [pick({ engineMissing: MFLUX_MISSING })] })).toContain("Iris: This model runs");
  });

  it("Automatic says how it chooses, unless the picker already does", () => {
    expect(render({ kind: "image", value: null })).toContain("Automatic uses the best installed model that keeps a character&#x27;s look, or the quickest one when none is installed.");
    expect(render({ kind: "video", value: null })).toContain("Automatic uses the best installed model that starts a clip from its picture.");
    expect(render({ kind: "image", value: null, automaticHint: false })).toBe("");
  });
});
