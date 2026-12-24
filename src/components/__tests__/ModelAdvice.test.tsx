import { renderToStaticMarkup } from "react-dom/server";
import i18next from "i18next";
import { afterEach, describe, expect, it } from "vitest";
import de from "../../locales/de/studio.json";
import { ModelAdviceLine, WordsOnlyNotice } from "../studio/ModelAdvice";
import {
  adviceBeforeText,
  adviceLicenceText,
  adviceOf,
  adviceOptionLabel,
  pictureInputText,
  recommendedFamiliesFirst,
  recommendedFirst,
  recommendedFor,
} from "../studio/adviceText";
import type { ModelAdvicePick, PictureInput } from "../../types";

const t = (_key: string, options: Record<string, unknown>) =>
  String(options.defaultValue).replace(/\{(\w+)\}/g, (_match, name: string) => String(options[name]));

const input = (use: PictureInput["use"], count = 0, endFrame = false): PictureInput => ({ use, count, endFrame, soundGuide: false });

function pick(over: Partial<ModelAdvicePick> = {}): ModelAdvicePick {
  return {
    job: "pictures-look", pick: "best", id: "klein", name: "Klein", reason: "Keeps a character's look from up to 4 pictures.",
    thin: false, tight: false, installed: true, sizeGb: 8.1, gated: false, seconds: 30, licence: null, ...over,
  };
}

const iris = { id: "iris", name: "Iris" };
const klein = { id: "klein", name: "Klein", advice: [pick(), pick({ job: "pictures", pick: "faster" })] };
const qwen = { id: "qwen", name: "Qwen", advice: [pick({ job: "pictures", id: "qwen", name: "Qwen" })] };

describe("what pictures a model takes, in one line", () => {
  it("says each case in plain words", () => {
    expect(pictureInputText(t, input("look", 4))).toBe("Takes pictures: keeps a character's look (up to 4)");
    expect(pictureInputText(t, input("start", 1))).toBe("Starts from a picture");
    expect(pictureInputText(t, input("start", 2, true))).toBe("Starts from a picture, and can end on one");
    expect(pictureInputText(t, input("redraw", 1))).toContain("redraws it");
    expect(pictureInputText(t, input("none"))).toBe("Words only: cannot use your pictures");
    expect(pictureInputText(t, undefined)).toBe("Words only: cannot use your pictures");
  });
});

describe("the recommended model of a job", () => {
  it("is found among the rows, by job and by pick", () => {
    expect(recommendedFor([iris, klein, qwen], "pictures")?.id).toBe("qwen");
    expect(recommendedFor([iris, klein, qwen], "pictures", "faster")?.id).toBe("klein");
    expect(recommendedFor([iris, klein, qwen], "pictures-look")?.id).toBe("klein");
    expect(recommendedFor([iris], "pictures")).toBeNull();
    expect(adviceOf(klein, ["pictures"])?.pick).toBe("faster");
    expect(adviceOf(iris, ["pictures"])).toBeNull();
  });

  it("comes first in the picker and is marked there", () => {
    expect(recommendedFirst([iris, klein, qwen], ["pictures"]).map((row) => row.id)).toEqual(["qwen", "klein", "iris"]);
    expect(recommendedFirst([iris, klein, qwen], ["pictures-look"]).map((row) => row.id)).toEqual(["klein", "iris", "qwen"]);
    const families = [{ id: "a", variants: [iris] }, { id: "b", variants: [iris, qwen] }];
    const sorted = recommendedFamiliesFirst(families, ["pictures"]);
    expect(sorted.map((family) => family.id)).toEqual(["b", "a"]);
    expect(sorted[0].variants[0].id).toBe("qwen");
    expect(adviceOptionLabel(t, "Qwen", qwen, ["pictures"])).toBe("Qwen (recommended)");
    expect(adviceOptionLabel(t, "Klein", klein, ["pictures"])).toBe("Klein (faster)");
    expect(adviceOptionLabel(t, "Iris", iris, ["pictures"])).toBe("Iris");
    const waits = { ...iris, availableLocally: true, engineMissing: { engine: "mflux", name: "mflux", installable: true, noBuild: false, downloadGb: 1, message: "" } };
    expect(adviceOptionLabel(t, "Iris", { ...waits, fit: { status: "wont-fit" } }, ["pictures"])).toBe("Iris · Needs mflux");
    expect(adviceOptionLabel(t, "Iris", { ...waits, fit: { status: "wont-fit", overTotal: true } }, ["pictures"])).toBe("Iris · Probably too large here");
    const onDisk = { ...iris, availableLocally: true };
    expect(adviceOptionLabel(t, "Iris", { ...onDisk, fit: { status: "wont-fit", needGb: 12, usableGb: 9.6 } }, ["pictures"])).toBe("Iris · Probably too large here");
    expect(adviceOptionLabel(t, "Iris", { ...onDisk, fit: { status: "wont-fit", needGb: 8.9, usableGb: 9.6 } }, ["pictures"])).toBe("Iris · Only just enough memory");
  });

  it("names a licence that limits or forbids commercial use", () => {
    expect(adviceLicenceText(t, pick())).toBeNull();
    expect(adviceLicenceText(t, pick({ licence: { name: "Research licence", commercial: "no" } }))).toBe("Research licence: no commercial use.");
    expect(adviceLicenceText(t, pick({ licence: { name: "Community licence", commercial: "limited" } }))).toBe(
      "Community licence: limits commercial use.",
    );
  });
});

describe("ModelAdviceLine", () => {
  it("says words only for a model that takes no picture, with no recommended mark", () => {
    const html = renderToStaticMarkup(<ModelAdviceLine pictureInput={input("none")} row={iris} jobs={["pictures"]} />);
    expect(html).toContain("Words only: cannot use your pictures");
    expect(html).toContain("model-advice__pictures--none");
    expect(html).not.toContain("Recommended");
  });

  it("marks the recommended model with its reason, a tight fit and its licence", () => {
    const row = { id: "klein", advice: [pick({ tight: true, licence: { name: "Community licence", commercial: "limited" } })] };
    const html = renderToStaticMarkup(<ModelAdviceLine pictureInput={input("look", 4)} row={row} jobs={["pictures-look"]} />);
    expect(html).toContain("Takes pictures: keeps a character&#x27;s look (up to 4)");
    expect(html).toContain('<span class="badge accent">Recommended</span>');
    expect(html).toContain("Keeps a character&#x27;s look from up to 4 pictures.");
    expect(html).toContain("A tight fit on this computer");
    expect(html).not.toContain("slowly");
    expect(html).toContain("Community licence: limits commercial use.");
  });

  it("says that a tight pick is slow on a computer without a graphics card, also before it is downloaded", () => {
    const slow = pick({ tight: true, slow: true });
    const html = renderToStaticMarkup(<ModelAdviceLine pictureInput={input("look", 4)} row={{ id: "klein", advice: [slow] }} jobs={["pictures-look"]} />);
    expect(html).toContain("close other apps first. It works without a graphics card, but slowly.");
    const suggested = renderToStaticMarkup(
      <ModelAdviceLine pictureInput={input("none")} row={iris} jobs={["pictures-look"]} suggest={{ ...slow, installed: false }} onGet={() => undefined} />,
    );
    expect(suggested).toContain("It works without a graphics card, but slowly.");
  });

  it("names a better-ranked model that is only a tight fit here, under the pick that fits", () => {
    const row = { id: "klein", advice: [pick({ better: { id: "qwen", name: "Qwen" } })] };
    const html = renderToStaticMarkup(<ModelAdviceLine pictureInput={input("look", 4)} row={row} jobs={["pictures-look"]} />);
    expect(html).toContain("Better, but tight here: Qwen.");
    const plain = renderToStaticMarkup(<ModelAdviceLine pictureInput={input("look", 4)} row={klein} jobs={["pictures-look"]} />);
    expect(plain).not.toContain("Better, but tight");
  });

  it("names a recommended model that is not installed, with a button to get it", () => {
    const suggest = pick({ id: "qwen", name: "Qwen", job: "pictures", installed: false, sizeGb: 23 });
    const html = renderToStaticMarkup(
      <ModelAdviceLine pictureInput={input("none")} row={iris} jobs={["pictures"]} suggest={suggest} onGet={() => undefined} />,
    );
    expect(html).toContain("Qwen, not installed.");
    expect(html).toContain("Get Qwen (23 GB)");
    // Nothing more to say when the chosen model is the recommended one, or the recommended one is installed.
    const installed = renderToStaticMarkup(
      <ModelAdviceLine pictureInput={input("none")} row={iris} jobs={["pictures"]} suggest={{ ...suggest, installed: true }} onGet={() => undefined} />,
    );
    expect(installed).not.toContain("not installed");
  });

  it("offers to switch to a recommended model that is installed, where the picker can (a film)", () => {
    const suggest = pick();
    const html = renderToStaticMarkup(
      <ModelAdviceLine pictureInput={input("none")} row={iris} jobs={["pictures-look"]} suggest={suggest} offerInstalled onSwitch={() => undefined} />,
    );
    expect(html).toContain("Klein. Keeps a character&#x27;s look from up to 4 pictures.");
    expect(html).toContain(">Switch to Klein</button>");
    expect(html).not.toContain("not installed");
    // The chosen model is the recommended one: nothing to switch to.
    const chosen = renderToStaticMarkup(
      <ModelAdviceLine pictureInput={input("look", 4)} row={klein} jobs={["pictures-look"]} suggest={suggest} offerInstalled onSwitch={() => undefined} />,
    );
    expect(chosen).not.toContain("Switch to");
  });

  it("names the model that does take pictures under a words-only model, with one button", () => {
    const html = renderToStaticMarkup(
      <ModelAdviceLine pictureInput={input("none")} row={iris} jobs={["pictures"]} forPictures={pick()} onSwitch={() => undefined} onGet={() => undefined} />,
    );
    expect(html).toContain("To use your pictures, choose Klein.");
    expect(html).toContain("Switch to Klein");
    const missing = renderToStaticMarkup(
      <ModelAdviceLine pictureInput={input("none")} row={iris} jobs={["pictures"]} forPictures={pick({ installed: false })} onSwitch={() => undefined} onGet={() => undefined} />,
    );
    expect(missing).toContain("Get Klein (8.1 GB)");
    expect(missing).not.toContain("Switch to");
    // A model that takes pictures needs no pointer to another.
    const takes = renderToStaticMarkup(
      <ModelAdviceLine pictureInput={input("redraw", 1)} row={qwen} jobs={["pictures"]} forPictures={pick()} onSwitch={() => undefined} />,
    );
    expect(takes).not.toContain("To use your pictures");
  });

  it("says when a model to download asks for its terms to be accepted first", () => {
    const suggest = pick({ id: "qwen", name: "Qwen", job: "pictures", installed: false, gated: true });
    const html = renderToStaticMarkup(
      <ModelAdviceLine pictureInput={input("look", 4)} row={klein} jobs={["pictures-look"]} suggest={suggest} forPictures={null} onGet={() => undefined} />,
    );
    expect(html).not.toContain("Accept its terms");
    const other = renderToStaticMarkup(
      <ModelAdviceLine pictureInput={input("none")} row={iris} jobs={["pictures"]} suggest={suggest} onGet={() => undefined} />,
    );
    expect(other).toContain("Accept its terms on Hugging Face before the download.");
    const pointer = renderToStaticMarkup(
      <ModelAdviceLine pictureInput={input("none")} row={iris} jobs={["pictures"]} forPictures={pick({ installed: false, gated: true })} onGet={() => undefined} />,
    );
    expect(pointer).toContain("Accept its terms on Hugging Face before the download.");
    // Installed: the terms were accepted already.
    expect(adviceBeforeText(t, pick({ gated: true }))).toBeNull();
  });

  it("says before the click that a recommended model brings its engine, with the size (M11)", () => {
    const gap = { engine: "mflux", name: "mflux", installable: true, downloadGb: 1.3, message: "" };
    const suggest = pick({ id: "qwen", name: "Qwen", job: "pictures", installed: false, engineMissing: gap });
    const html = renderToStaticMarkup(
      <ModelAdviceLine pictureInput={input("none")} row={iris} jobs={["pictures"]} suggest={suggest} onGet={() => undefined} />,
    );
    expect(html).toContain("The download also installs its mflux engine (about 1.3 GB).");
    // Already on disk: it still needs the engine.
    expect(adviceBeforeText(t, pick({ engineMissing: gap }))).toBe("This model runs on the mflux engine, which is not installed yet.");
  });

  it("quiet: one muted Better options line holds the advice, and words only is never amber (MEDIA-15)", () => {
    const suggest = pick({ id: "qwen", name: "Qwen", job: "pictures", installed: false, sizeGb: 23 });
    const html = renderToStaticMarkup(
      <ModelAdviceLine pictureInput={input("none")} row={iris} jobs={["pictures"]} suggest={suggest} forPictures={pick()} onGet={() => undefined} onSwitch={() => undefined} quiet />,
    );
    expect(html).toMatch(/^<details class="model-advice model-advice--quiet"><summary class="model-advice__summary">Better options: 2<\/summary>/);
    expect(html).toContain("Words only: cannot use your pictures");
    expect(html).not.toContain("model-advice__pictures--none");
    expect(html).toContain("Get Qwen (23 GB)");
    // Nothing better to offer: the line stays as it is, still not amber.
    const best = renderToStaticMarkup(<ModelAdviceLine pictureInput={input("look", 4)} row={klein} jobs={["pictures-look"]} quiet />);
    expect(best).not.toContain("<details");
    expect(best).toContain("Recommended");
  });

  it("leaves the picture line out where pictures never apply (music)", () => {
    expect(renderToStaticMarkup(<ModelAdviceLine showPictureInput={false} row={iris} jobs={["song"]} />)).toBe("");
    const html = renderToStaticMarkup(
      <ModelAdviceLine showPictureInput={false} row={{ id: "ace", advice: [pick({ job: "song", id: "ace" })] }} jobs={["song"]} />,
    );
    expect(html).toContain("Recommended");
    expect(html).not.toContain("Words only");
  });
});

describe("WordsOnlyNotice", () => {
  it("names the recommended model with one button to switch to it", () => {
    const html = renderToStaticMarkup(
      <WordsOnlyNotice model="Iris-3B" about="cast" recommended={pick()} onSwitch={() => undefined} onGet={() => undefined} />,
    );
    expect(html).toContain('role="status"');
    expect(html).toContain("Iris-3B cannot keep your cast&#x27;s look");
    expect(html).toContain("Recommended: Klein. Keeps a character&#x27;s look from up to 4 pictures.");
    expect(html).toContain("Switch to Klein");
    expect(html).not.toContain("Get Klein");
  });

  it("offers to get the recommended model when it is not installed, with the size of the download", () => {
    const html = renderToStaticMarkup(
      <WordsOnlyNotice model="Wan 2.1" about="start" recommended={pick({ installed: false })} onSwitch={() => undefined} onGet={() => undefined} />,
    );
    expect(html).toContain("Wan 2.1 cannot use your pictures");
    expect(html).toContain("your start picture is left out");
    expect(html).toContain("Get Klein (8.1 GB)");
    expect(html).not.toContain("Switch to");
  });

  it("a film: a pictures model from words only, and a clips model that cannot start from a picture", () => {
    const film = renderToStaticMarkup(<WordsOnlyNotice model="Iris-3B" about="film" recommended={pick()} onSwitch={() => undefined} />);
    expect(film).toContain("Iris-3B cannot keep a character&#x27;s look");
    expect(film).toContain("It makes pictures from words only, so the characters may look different in each shot.");
    const shot = renderToStaticMarkup(<WordsOnlyNotice model="Wan" about="shot" recommended={null} />);
    expect(shot).toContain("Wan cannot start a clip from a picture");
  });

  it("says when the model to get asks for its terms to be accepted first", () => {
    const html = renderToStaticMarkup(
      <WordsOnlyNotice model="Iris-3B" about="picture" recommended={pick({ installed: false, gated: true })} onGet={() => undefined} />,
    );
    expect(html).toContain("Accept its terms on Hugging Face before the download.");
  });

  it("says so when no model that takes pictures runs here, and can still remove the pictures", () => {
    const html = renderToStaticMarkup(<WordsOnlyNotice model="Iris-3B" about="picture" recommended={null} onRemove={() => undefined} />);
    expect(html).toContain("No model that can use pictures fits this computer.");
    expect(html).toContain("Remove the pictures");
  });
});

describe("the reason in the app's language", () => {
  afterEach(async () => {
    i18next.removeResourceBundle("de", "studio");
    await i18next.changeLanguage("en");
  });

  it("is German wherever a reason is shown, and the catalogue's English for a key the app does not know", async () => {
    i18next.addResourceBundle("de", "studio", de);
    await i18next.changeLanguage("de");
    const said = pick({ say: { key: "lookFlux3Klein" }, installed: false });
    const own = renderToStaticMarkup(<ModelAdviceLine row={{ ...iris, advice: [said] }} jobs={["pictures-look"]} />);
    const other = renderToStaticMarkup(<ModelAdviceLine row={iris} jobs={["pictures-look"]} suggest={said} />);
    const notice = renderToStaticMarkup(<WordsOnlyNotice model="Iris" about="picture" recommended={said} />);
    for (const html of [own, other, notice]) {
      expect(html).toContain("Behält das Aussehen einer Figur aus bis zu 4 Bildern");
      expect(html).not.toContain("Keeps a character");
    }
    const newer = pick({ say: { key: "notYetKnown" } });
    expect(renderToStaticMarkup(<ModelAdviceLine row={{ ...iris, advice: [newer] }} jobs={["pictures-look"]} />)).toContain("look from up to 4 pictures.");
  });
});
