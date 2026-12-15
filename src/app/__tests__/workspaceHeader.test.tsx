import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { PAGE_HEADER_ACTIONS_ID } from "../../components/PageHeaderActions";
import { tabs } from "../../constants";
import type { TabId } from "../../types";
import { setFilmReturn } from "../../features/storyboard/filmReturn";
import { WorkspaceHeader } from "../WorkspaceHeader";

const header = (activeTab: TabId) => renderToStaticMarkup(<WorkspaceHeader activeTab={activeTab} />);

describe("WorkspaceHeader (D0176)", () => {
  it("names the page once, with its caption", () => {
    const html = header("image-studio");
    expect(html.match(/<h2>/g)).toHaveLength(1);
    expect(html).toContain("<h2>Image Studio</h2>");
    expect(html).toContain("<p>Prompt, generate, and iterate</p>");
  });

  it("carries the title on every tab, the Voice pages included", () => {
    for (const tab of tabs) {
      expect(header(tab.id), tab.id).toContain(tab.beta ? `<h2>${tab.label} <em` : `<h2>${tab.label}</h2>`);
    }
    // D0230: a beta page's title ends with an italic "beta", read out as "(beta)".
    expect(header("storyboard")).toContain('<h2>Studio Projects <em class="nav-beta" aria-hidden="true">beta</em><span class="sr-only">(beta)</span></h2>');
    expect(header("storyboard")).toContain("<p>Films made step by step, or with Do the rest for me</p>");
    // these two used to leave the title to the page (D-73)
    expect(header("voice-studio")).toContain("<h2>Voice Studio</h2>");
    expect(header("voice-gallery")).toContain("<h2>Voice Library</h2>");
  });

  it("shows no platform, architecture or cache chips", () => {
    const html = header("dashboard");
    expect(html).not.toContain("badge");
    expect(html).not.toContain("header-badges");
  });

  it("ends with the empty slot pages put their actions in", () => {
    const html = header("server");
    expect(html).toContain(`<div class="workspace-header__actions" id="${PAGE_HEADER_ACTIONS_ID}"></div></header>`);
  });

  it("offers the way back on the page a film opened, and nowhere else", () => {
    const opened = (activeTab: TabId) => renderToStaticMarkup(<WorkspaceHeader activeTab={activeTab} onOpenTab={() => undefined} />);
    expect(opened("chat-models")).not.toContain("Back to");
    setFilmReturn({ tab: "chat-models", film: "Night Ferry" });
    expect(opened("chat-models")).toMatch(/<button[^>]*class="workspace-header__back"[^>]*>Back to Night Ferry<\/button>/);
    expect(opened("image-models")).not.toContain("Back to");
    setFilmReturn(null);
  });
});
