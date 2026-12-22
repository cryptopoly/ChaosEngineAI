/** FE-18: the abilities in the model family details carry the Models list's translated labels and no emoji. */
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it } from "vitest";
import { CAPABILITY_META } from "../../constants";
import { changeLocale } from "../../i18n";
import de from "../../locales/de/library.json";
import { CapabilityStrip } from "../CapabilityStrip";

const all = Object.keys(CAPABILITY_META);
const labels = (html: string) => [...html.matchAll(/<span[^>]*>([^<]*)<\/span>/g)].map((match) => match[1]);

describe("CapabilityStrip", () => {
  afterEach(async () => {
    await changeLocale("en");
  });

  it("shows each ability as its label alone", () => {
    const html = renderToStaticMarkup(<CapabilityStrip capabilities={all} max={12} />);
    expect(labels(html)).toEqual(all.map((id) => CAPABILITY_META[id].shortLabel));
    expect(html).not.toMatch(/\p{Extended_Pictographic}/u);
  });

  it("follows the app's language, in the label and the tooltip", async () => {
    await changeLocale("de");
    const html = renderToStaticMarkup(<CapabilityStrip capabilities={["Tool use", "vision"]} />);
    expect(labels(html)).toEqual([de.onlineModels.capability.short["tool-use"], de.onlineModels.capability.short.vision]);
    expect(html).toContain(`title="${de.onlineModels.capability.title["tool-use"]}"`);
  });

  it("names an ability the app does not know", () => {
    expect(labels(renderToStaticMarkup(<CapabilityStrip capabilities={["quantum"]} />))).toEqual(["QUAN"]);
  });
});
