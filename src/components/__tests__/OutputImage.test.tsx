import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { fetchImagePreviewBlobUrl } from "../../api";
import { OutputImage } from "../OutputImage";

const ADDRESS = "/api/images/outputs/img-1/preview";

afterEach(() => vi.unstubAllGlobals());

describe("OutputImage (M2)", () => {
  it("never hands an API address to the page: an img cannot sign in", () => {
    const html = renderToStaticMarkup(<OutputImage src={ADDRESS} alt="a pier" className="input-image-thumb" />);
    expect(html).not.toContain("<img");
    expect(html).not.toContain("/api/");
    expect(html).toContain("output-image-wait input-image-thumb");
  });

  it("shows a picture that is already in hand as it is", () => {
    const html = renderToStaticMarkup(<OutputImage src="data:image/png;base64,AA==" alt="a pier" className="image-output-preview" />);
    expect(html).toContain('<img src="data:image/png;base64,AA==" alt="a pier" class="image-output-preview" loading="lazy"/>');
  });

  it("says so when there is no picture to show", () => {
    expect(renderToStaticMarkup(<OutputImage src="" alt="a pier" />)).toContain('aria-label="a pier. This picture could not be shown."');
    expect(renderToStaticMarkup(<OutputImage src="" alt="" large />)).toContain("<span>This picture could not be shown.</span>");
  });
});

describe("fetchImagePreviewBlobUrl", () => {
  it("asks for the size it needs and gives an object URL", async () => {
    const asked: string[] = [];
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      asked.push(String(input instanceof Request ? input.url : input));
      return new Response(new Blob(["x"], { type: "image/webp" }), { status: 200 });
    }));
    const url = await fetchImagePreviewBlobUrl(ADDRESS, 640);
    expect(url).toMatch(/^blob:/);
    expect(asked[asked.length - 1]).toMatch(/\/api\/images\/outputs\/img-1\/preview\?size=640$/);
    URL.revokeObjectURL(url);
  });

  it("rejects when the backend has no picture", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response("", { status: 404 })));
    await expect(fetchImagePreviewBlobUrl(ADDRESS, 640)).rejects.toThrow("404");
  });
});
