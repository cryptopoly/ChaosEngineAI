import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { StudioStatusLine, statusLineText } from "../studio/StudioStatusLine";

const t = (_key: string, options: Record<string, unknown>) =>
  String(options.defaultValue).replace(/\{(\w+)\}/g, (_match, name: string) => String(options[name]));

describe("statusLineText", () => {
  it("says each state in words, then the size", () => {
    expect(statusLineText(t, { state: "ready", sizeGb: 4.2 })).toBe("Ready · 4.2 GB");
    expect(statusLineText(t, { state: "loadsOnFirstRun", sizeGb: 12 })).toBe("Installed, loads on first run · 12 GB");
    expect(statusLineText(t, { state: "notInstalled", sizeGb: 23.96 })).toBe("Not installed · 24 GB");
  });

  it("leaves an unknown size out instead of printing a placeholder", () => {
    expect(statusLineText(t, { state: "ready" })).toBe("Ready");
    expect(statusLineText(t, { state: "ready", sizeGb: null })).toBe("Ready");
    expect(statusLineText(t, { state: "ready", sizeGb: 0 })).toBe("Ready");
    expect(statusLineText(t, { state: "ready", sizeGb: Number.NaN })).toBe("Ready");
  });

  it("adds the short facts that are set, and takes a label in place of the state sentence", () => {
    expect(statusLineText(t, { state: "ready", sizeGb: 9, facts: ["makes sound", false, null, undefined, "", "up to 768 x 512"] })).toBe(
      "Ready · 9 GB · makes sound · up to 768 x 512",
    );
    expect(statusLineText(t, { state: "loadsOnFirstRun", label: "Loading into memory…", sizeGb: 9 })).toBe("Loading into memory… · 9 GB");
  });
});

describe("StudioStatusLine", () => {
  it("is one announced line with the state on the root, and no Details button without details", () => {
    const html = renderToStaticMarkup(<StudioStatusLine state="loadsOnFirstRun" sizeGb={4.2} />);
    expect(html).toContain('class="studio-status studio-status--loadsOnFirstRun"');
    expect(html).toContain('<span class="studio-status__text" role="status">Installed, loads on first run · 4.2 GB</span>');
    expect(html).toContain('class="studio-status__dot" aria-hidden="true"');
    expect(html).not.toContain("studio-status__details");
    expect(html).not.toContain("studio-status__popover");
  });

  it("keeps the details behind a closed Details button", () => {
    const html = renderToStaticMarkup(<StudioStatusLine state="ready" details={<p>Engine: stable-diffusion.cpp</p>} />);
    expect(html).toMatch(/<button type="button" class="studio-status__details" aria-expanded="false">Details<\/button>/);
    expect(html).not.toContain("Engine: stable-diffusion.cpp");
  });

  it("shows the details in a named dialog the button points at when open", () => {
    const html = renderToStaticMarkup(
      <StudioStatusLine state="ready" details={<p>Engine: stable-diffusion.cpp</p>} defaultDetailsOpen />,
    );
    const id = /aria-controls="([^"]+)"/.exec(html)?.[1];
    expect(id).toBeTruthy();
    expect(html).toContain('aria-expanded="true"');
    expect(html).toContain(`<div id="${id}" class="studio-status__popover" role="dialog" aria-label="Model and runtime details">`);
    expect(html).toContain("Engine: stable-diffusion.cpp");
  });

  it("puts the next step beside a model that is not installed", () => {
    const html = renderToStaticMarkup(
      <StudioStatusLine state="notInstalled" sizeGb={24} action={<button type="button">Download</button>} />,
    );
    expect(html).toContain("Not installed · 24 GB");
    expect(html).toContain('<span class="studio-status__action"><button type="button">Download</button></span>');
  });
});
