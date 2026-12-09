import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { StartHereCard, startHereAreas } from "../StartHereCard";

describe("StartHereCard", () => {
  it("says a model is needed first and links every area's Models page, naming no model", () => {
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
});
