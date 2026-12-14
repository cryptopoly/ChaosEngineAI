import { useEffect } from "react";
import { useTranslation } from "react-i18next";
import { BetaMark } from "../components/BetaMark";
import { PAGE_HEADER_ACTIONS_ID } from "../components/PageHeaderActions";
import { tabs } from "../constants";
import { setFilmReturn, useFilmReturn } from "../features/storyboard/filmReturn";
import { projectName, useProjectRoute } from "../features/storyboard/projectRoute";
import type { TabId } from "../types";
import "./workspaceHeader.css";

/**
 * The page's one title (D0176): the tab's name and caption, or the open project's name, and on the right the
 * slot a page fills with its page-level actions through `PageHeaderActions`. Pages do not repeat the name in
 * their first panel. Platform and cache chips live in Settings > Diagnostics.
 */
export function WorkspaceHeader({ activeTab, onOpenTab }: { activeTab: TabId; onOpenTab?: (tab: TabId) => void }) {
  const { t: tCommon } = useTranslation("common");
  const { t: tStudio } = useTranslation("studio");
  // A page a film opened (its Models pages, Settings) offers the way back, until another page is opened.
  const fromFilm = useFilmReturn();
  useEffect(() => {
    if (fromFilm !== null && fromFilm.tab !== activeTab) setFilmReturn(null);
  }, [fromFilm, activeTab]);
  // With a project open, the header names the project once instead of repeating "Studio Projects".
  const [route] = useProjectRoute();
  const openName = activeTab === "storyboard" ? projectName(route.projectId) : null;
  const tab = tabs.find((entry) => entry.id === activeTab);
  const filmName = fromFilm?.tab === activeTab && onOpenTab ? fromFilm.film : null;
  return (
    <header className="workspace-header">
      {openName ? (
        <div className="workspace-header__project">
          <span className="eyebrow">
            {tCommon("tabs.projects", { defaultValue: "Studio Projects" })}
            <BetaMark />
          </span>
          {/* A long name keeps to two lines here; its tooltip shows it in full. */}
          <h2 title={openName}>{openName}</h2>
        </div>
      ) : (
        <div>
          {filmName ? (
            <button type="button" className="workspace-header__back" onClick={() => onOpenTab?.("storyboard")}>
              {tStudio("lead.backToFilm", { film: filmName, defaultValue: "Back to {film}" })}
            </button>
          ) : null}
          <span className="eyebrow">{tCommon("app.workspace", { defaultValue: "Workspace" })}</span>
          <h2>
            {tab ? tCommon(tab.labelKey, { defaultValue: tab.label }) : null}
            {tab?.beta ? <BetaMark /> : null}
          </h2>
          <p>{tab ? tCommon(tab.captionKey, { defaultValue: tab.caption }) : null}</p>
        </div>
      )}
      <div className="workspace-header__actions" id={PAGE_HEADER_ACTIONS_ID} />
    </header>
  );
}
