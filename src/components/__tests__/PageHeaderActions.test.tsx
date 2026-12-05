import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { PAGE_HEADER_ACTIONS_ID, PageHeaderActions } from "../PageHeaderActions";

afterEach(() => vi.unstubAllGlobals());

describe("PageHeaderActions", () => {
  it("renders its buttons in place when there is no workspace header", () => {
    const html = renderToStaticMarkup(
      <div className="page">
        <PageHeaderActions>
          <button type="button">Models</button>
        </PageHeaderActions>
      </div>,
    );
    expect(html).toBe('<div class="page"><button type="button">Models</button></div>');
  });

  it("looks for the header's slot by its id", () => {
    const getElementById = vi.fn(() => null);
    vi.stubGlobal("document", { getElementById });
    renderToStaticMarkup(
      <PageHeaderActions>
        <button type="button">Models</button>
      </PageHeaderActions>,
    );
    expect(getElementById).toHaveBeenCalledWith(PAGE_HEADER_ACTIONS_ID);
    expect(PAGE_HEADER_ACTIONS_ID).toBe("workspace-header-actions");
  });
});
