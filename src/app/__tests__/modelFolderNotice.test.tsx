import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { ModelFolderNotice } from "../ModelFolderNotice";
import { loadTabView, tabViewFor } from "../tabViews";
import type { AppTabContext } from "../context";

const at = (modelFolderMissing: string | null) =>
  renderToStaticMarkup(<ModelFolderNotice ctx={{ workspace: { settings: { modelFolderMissing } }, setActiveTab: vi.fn() } as unknown as AppTabContext} />);

describe("A missing model folder on the Models pages (MS-04)", () => {
  it("names the folder and leads to Storage, and says nothing while it is there", () => {
    expect(at("/Volumes/AI/models")).toContain("/Volumes/AI/models");
    expect(at("/Volumes/AI/models")).toContain("Open Storage");
    expect(at(null)).toBe("");
  });

  it("a page loaded a second time stays the same component, so it is not started anew", async () => {
    await loadTabView("music-models");
    const first = tabViewFor("music-models", true);
    await loadTabView("music-models");
    expect(first).not.toBeNull();
    expect(tabViewFor("music-models", true)).toBe(first);
  });
});
