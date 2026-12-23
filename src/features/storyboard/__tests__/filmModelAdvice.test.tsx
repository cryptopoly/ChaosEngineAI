import { renderToStaticMarkup } from "react-dom/server";
import { beforeAll, describe, expect, it, vi } from "vitest";
import { MFLUX_MISSING, SDCPP_INSTALLABLE, SDCPP_MISSING, SDCPP_STATUS } from "../../../components/models/__tests__/fixtures";
import { FilmAdviceContext, FilmModelAdvice, type AdvisedModel, type FilmAdvice } from "../FilmModelAdvice";
import { installSdcpp } from "../../../hooks/useSdcppInstall";
import type { EngineMissing, ModelAdvicePick, PictureInput } from "../../../types";

vi.mock("../../../api/sdcpp", () => ({ startSdcppInstall: () => Promise.resolve(SDCPP_STATUS) }));
beforeAll(() => installSdcpp()); // the button shows once the app knows the download's size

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
      <FilmModelAdvice onPick={() => undefined} other={null} {...props} />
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

  it("a chosen model that is probably too large as well gives both reasons over one Install; one that cannot run here gets none", () => {
    const klein = (over: Partial<AdvisedModel>): FilmAdvice => ({ ...advice, image: [advice.image[0], { ...advice.image[1], availableLocally: true, engineMissing: SDCPP_INSTALLABLE, ...over }] });
    const large = { status: "wont-fit", needGb: 60.2, usableGb: 48 };
    const html = render({ kind: "image", value: "klein" }, klein({ fit: large }));
    expect(html).toContain("Klein: This model runs on the stable-diffusion.cpp engine, which is not installed yet. It is also probably too large for this computer: it takes about 60.2 GB");
    expect(html.match(/>Install \(/g)).toHaveLength(1);
    expect(render({ kind: "image", value: "klein" }, klein({ fit: { ...large, overTotal: true } }))).not.toContain("engine-missing");
  });

  it("New project: a chosen model larger than all the memory says so, with or without its engine, and offers no Install", () => {
    const said = "Klein is downloaded, but it cannot run on this computer: it takes about 90.2 GB, more than all of its memory. Choose a smaller model.";
    const fit = { status: "wont-fit", needGb: 90.2, usableGb: 48, overTotal: true };
    for (const engineMissing of [SDCPP_INSTALLABLE, MFLUX_MISSING, null]) {
      const films = { ...advice, image: [advice.image[0], { ...advice.image[1], availableLocally: true, engineMissing, fit }] };
      const html = render({ kind: "image", value: "klein", saysCannotRun: true }, films);
      expect(html).toContain(said);
      expect(html).not.toContain(">Install (");
      expect(render({ kind: "image", value: "klein" }, films)).not.toContain(said); // Overview's own note says it there
      expect(render({ kind: "image", value: "iris", saysCannotRun: true }, films)).not.toContain(said);
    }
    const away = { ...advice, image: [advice.image[0], { ...advice.image[1], availableLocally: false, fit }] };
    expect(render({ kind: "image", value: "klein", saysCannotRun: true }, away)).not.toContain("is downloaded");
  });

  describe("pictures and clips that wait for the same program (one dialog, one Install button)", () => {
    const gapped = (row: AdvisedModel, gap: EngineMissing): AdvisedModel => ({
      ...row, availableLocally: true, engineMissing: gap, advice: row.advice?.map((entry) => ({ ...entry, engineMissing: gap })),
    });
    const [iris, klein] = advice.image;
    const [wan, ltx] = advice.video;
    const both = (films: Partial<FilmAdvice>, image: string | null = null, video: string | null = null) => renderToStaticMarkup(
      <FilmAdviceContext.Provider value={{ ...advice, ...films }}>
        <FilmModelAdvice kind="image" automaticHint={false} value={image} other={video} onPick={() => undefined} />
        <hr />
        <FilmModelAdvice kind="video" automaticHint={false} value={video} other={image} onPick={() => undefined} />
      </FilmAdviceContext.Provider>,
    ).split("<hr/>");
    const installs = (html: string) => html.match(/>Install \(/g)?.length ?? 0;
    const ONCE = "Klein and LTX run on the stable-diffusion.cpp engine, which is not installed yet.";

    it("is said once under the last picker, naming both, recommended or chosen", () => {
      const films = { image: [iris, gapped(klein, SDCPP_INSTALLABLE)], video: [wan, gapped(ltx, SDCPP_INSTALLABLE)] };
      for (const [image, video] of [[null, null], ["klein", null], [null, "ltx"], ["klein", "ltx"]]) {
        const [pictures, clips] = both(films, image, video);
        expect(pictures).not.toContain("engine-missing");
        expect(clips).toContain(ONCE);
        expect(clips).toContain("callout warning engine-missing");
        expect([installs(pictures), installs(clips)]).toEqual([0, 1]);
      }
    });

    it("stays quiet only when neither model is the one in use", () => {
      const quiet = both({ image: [gapped(iris, SDCPP_INSTALLABLE), klein], video: [gapped(wan, SDCPP_INSTALLABLE), ltx] });
      expect(quiet[1]).toContain('class="muted-text engine-missing"');
      expect(quiet[1]).toContain("Iris and Wan run on");
      const one = both({ image: [gapped(iris, SDCPP_INSTALLABLE), klein], video: [wan, gapped(ltx, SDCPP_INSTALLABLE)] });
      expect(one[1]).toContain("callout warning engine-missing");
      for (const place of [quiet, one]) expect([installs(place[0]), installs(place[1])]).toEqual([0, 1]);
    });

    it("the reason that the app cannot install it is said once too; two old builds keep both sentences over one button", () => {
      const none = both({ image: [gapped(iris, SDCPP_MISSING), klein], video: [gapped(wan, SDCPP_MISSING), ltx] }).join("");
      expect(none).toContain("Iris and Wan run on stable-diffusion.cpp, which the app cannot install on this computer. The ready-made build needs macOS 26 or newer.");
      expect(none.match(/needs macOS 26/g)).toHaveLength(1);
      const old = (minBuild: number) => ({ ...SDCPP_INSTALLABLE, build: 1213, minBuild });
      const aged = both({ image: [gapped(klein, old(1218))], video: [gapped(ltx, old(1220))] });
      expect(aged[1]).toContain("Klein: This model needs stable-diffusion.cpp build 1218 or newer.");
      expect(aged[1]).toContain("LTX: This model needs stable-diffusion.cpp build 1220 or newer.");
      expect([installs(aged[0]), installs(aged[1])]).toEqual([0, 1]);
    });

    it("one that is also too large keeps its own sentence beside the other's, over one button", () => {
      const large = { ...gapped(ltx, SDCPP_INSTALLABLE), fit: { status: "wont-fit", needGb: 60.2, usableGb: 48 } };
      const [pictures, clips] = both({ image: [iris, gapped(klein, SDCPP_INSTALLABLE)], video: [wan, large] }, "klein", "ltx");
      expect(clips).toContain("Klein: This model runs on the stable-diffusion.cpp engine, which is not installed yet. LTX: This model runs");
      expect(clips).toContain("It is also probably too large for this computer: it takes about 60.2 GB");
      expect([installs(pictures), installs(clips)]).toEqual([0, 1]);
    });

    it("one that waits alone, or for another program, keeps its own place", () => {
      const alone = both({ image: [iris, gapped(klein, SDCPP_INSTALLABLE)] });
      expect(alone[0]).toContain("Klein is the recommended model here.");
      expect([installs(alone[0]), installs(alone[1])]).toEqual([1, 0]);
      const nunchaku: EngineMissing = { ...SDCPP_MISSING, engine: "nunchaku", name: "Nunchaku", reasonCode: null };
      const two = both({ image: [gapped(klein, nunchaku)], video: [gapped(ltx, SDCPP_INSTALLABLE)] }, "klein", "ltx");
      expect(two[0]).toContain("needs a manual set-up");
      expect(two[1]).toContain("This model runs on the stable-diffusion.cpp engine, which is not installed yet.");
    });
  });

  it("Automatic says how it chooses, unless the picker already does", () => {
    expect(render({ kind: "image", value: null })).toContain("Automatic uses the best installed model that keeps a character&#x27;s look, or the quickest one when none is installed.");
    expect(render({ kind: "video", value: null })).toContain("Automatic uses the best installed model that starts a clip from its picture.");
    expect(render({ kind: "image", value: null, automaticHint: false })).toBe("");
  });
});
