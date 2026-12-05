import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { RESULT_BUTTON_LIMIT, StudioResultArea, splitResultActions, type StudioResultAction } from "../studio/StudioResultArea";

const noop = () => {};
const action = (id: string, label: string): StudioResultAction => ({ id, label, onSelect: noop });

describe("splitResultActions", () => {
  it("keeps two buttons and sends the rest to the menu, ahead of the menu's own items", () => {
    const { buttons, menuItems } = splitResultActions(
      [action("again", "Use settings"), action("vary", "Vary"), action("upscale", "Upscale")],
      [{ id: "delete", label: "Delete", onSelect: noop, danger: true }],
    );
    expect(RESULT_BUTTON_LIMIT).toBe(2);
    expect(buttons.map((item) => item.id)).toEqual(["again", "vary"]);
    expect(menuItems.map((item) => item.id)).toEqual(["upscale", "delete"]);
  });

  it("copes with no actions and no menu", () => {
    expect(splitResultActions()).toEqual({ buttons: [], menuItems: [] });
  });
});

describe("StudioResultArea", () => {
  it("gives the next step in one sentence when nothing has been made", () => {
    const html = renderToStaticMarkup(
      <StudioResultArea
        label="Latest image"
        emptyText="Describe a picture and press Generate image."
        emptyAction={<button type="button">Open Models</button>}
        onOpenGallery={noop}
      />,
    );
    expect(html).toContain('<section class="studio-result" aria-label="Latest image">');
    expect(html).toContain("<p>Describe a picture and press Generate image.</p>");
    expect(html).toContain("Open Models");
    // nothing to act on and nothing to browse yet
    expect(html).not.toContain("studio-result__latest");
    expect(html).not.toContain("studio-result__strip");
  });

  it("shows the latest result with its caption, two buttons and a menu", () => {
    const html = renderToStaticMarkup(
      <StudioResultArea
        label="Latest image"
        media={<img src="/a.png" alt="A lighthouse" />}
        caption="A lighthouse · 1024 x 1024 · 6.8 s"
        actions={[action("again", "Use settings"), action("vary", "Vary"), action("upscale", "Upscale")]}
        menu={[{ id: "delete", label: "Delete", onSelect: noop }]}
        emptyText="unused"
      />,
    );
    expect(html).toContain('<div class="studio-result__media"><img src="/a.png" alt="A lighthouse"/></div>');
    expect(html).toContain('<p class="studio-result__caption">A lighthouse · 1024 x 1024 · 6.8 s</p>');
    expect(html.match(/class="secondary-button"/g)).toHaveLength(2);
    expect(html).toContain(">Use settings</button>");
    expect(html).toContain(">Vary</button>");
    // the third action is not a button beside the result; the menu (closed here) holds it
    expect(html).not.toContain(">Upscale<");
    expect(html).toContain('aria-label="More actions"');
    expect(html).not.toContain("studio-result__empty");
  });

  it("has no menu button when two actions are all there is", () => {
    const html = renderToStaticMarkup(
      <StudioResultArea label="Latest clip" media={<video src="/a.mp4" />} actions={[action("again", "Use settings")]} emptyText="unused" />,
    );
    expect(html).not.toContain("action-menu");
  });

  it("lists recent results as named buttons, marks the picked one and ends with the gallery tile", () => {
    const html = renderToStaticMarkup(
      <StudioResultArea
        label="Latest image"
        media={<img src="/a.png" alt="" />}
        recent={[
          { id: "a", label: "A lighthouse", thumb: <img src="/a-thumb.png" alt="" /> },
          { id: "b", label: "A harbour", thumb: <img src="/b-thumb.png" alt="" /> },
        ]}
        selectedId="a"
        onSelect={noop}
        onOpenGallery={noop}
        emptyText="unused"
      />,
    );
    expect(html).toContain('<ul class="studio-result__strip" aria-label="Recent results">');
    expect(html).toContain('class="studio-result__thumb is-selected" aria-label="A lighthouse" aria-pressed="true"');
    expect(html).toContain('class="studio-result__thumb" aria-label="A harbour" aria-pressed="false"');
    const tile = html.indexOf("studio-result__gallery");
    expect(tile).toBeGreaterThan(html.indexOf("A harbour"));
    expect(html).toContain(">Open gallery</button>");
  });

  it("names the gallery tile as the Studio asks, and shows progress above the result", () => {
    const html = renderToStaticMarkup(
      <StudioResultArea
        label="Latest track"
        media={<audio src="/a.flac" />}
        status={<p>Making your track</p>}
        onOpenGallery={noop}
        galleryLabel="Open Library"
        emptyText="unused"
      />,
    );
    expect(html).toContain(">Open Library</button>");
    expect(html.indexOf("Making your track")).toBeLessThan(html.indexOf("studio-result__latest"));
  });
});
