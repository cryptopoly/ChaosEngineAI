import { useTranslation } from "react-i18next";
import { Panel } from "../../components/Panel";
import type { SidebarMode } from "../../types";
import { StrongBordersRow } from "./AccessibilityPanel";
import { THEME_CHOICES, UI_SCALES, useThemeChoice, type ThemeChoice, type UiScale } from "../../hooks";

export interface AppearancePanelProps {
  sidebarMode: SidebarMode;
  onSidebarModeChange: (mode: SidebarMode) => void;
  sidebarKeepAllOpen: boolean;
  onSidebarKeepAllOpenChange: (value: boolean) => void;
  showExperimentalTabs: boolean;
  onShowExperimentalTabsChange?: (value: boolean) => void;
  uiScale: UiScale;
  onUiScaleChange: (scale: UiScale) => void;
}

/** Settings > General > Appearance: theme, sidebar style, open groups, experimental tabs, UI scale and stronger borders. */
export function AppearancePanel({
  sidebarMode,
  onSidebarModeChange,
  sidebarKeepAllOpen,
  onSidebarKeepAllOpenChange,
  showExperimentalTabs,
  onShowExperimentalTabsChange,
  uiScale,
  onUiScaleChange,
}: AppearancePanelProps) {
  const { t } = useTranslation("common");
  const [theme, setTheme] = useThemeChoice();
  const themeLabel: Record<ThemeChoice, string> = {
    system: t("settingsTab.appearance.themeSystem", { defaultValue: "System" }),
    dark: t("settingsTab.appearance.themeDark", { defaultValue: "Dark" }),
    light: t("settingsTab.appearance.themeLight", { defaultValue: "Light" }),
  };
  return (
    <Panel
      title={t("settingsTab.appearance.title", { defaultValue: "Appearance" })}
      subtitle={t("settingsTab.appearance.subtitle", {
        defaultValue: "Theme, sidebar and size. Changes apply at once and are remembered.",
      })}
    >
      <div className="control-stack">
        <div className="field">
          <span id="settings-theme-label">{t("settingsTab.appearance.theme", { defaultValue: "Theme" })}</span>
          <div className="segmented" role="radiogroup" aria-labelledby="settings-theme-label">
            {THEME_CHOICES.map((choice) => (
              <button
                key={choice}
                type="button"
                role="radio"
                aria-checked={theme === choice}
                className={theme === choice ? "segment active" : "segment"}
                data-testid={`theme-${choice}`}
                onClick={() => setTheme(choice)}
              >
                {themeLabel[choice]}
              </button>
            ))}
          </div>
        </div>
        <p className="help-text">
          {t("settingsTab.appearance.themeHelp", {
            defaultValue: "System follows your computer's light or dark setting. Applies immediately.",
          })}
        </p>
        <div className="field">
          <span id="settings-sidebar-style-label">
            {t("settingsTab.appearance.sidebarStyleAria", { defaultValue: "Sidebar style" })}
          </span>
          <div className="segmented" role="radiogroup" aria-labelledby="settings-sidebar-style-label">
            <button
              type="button"
              role="radio"
              aria-checked={sidebarMode === "collapsible"}
              className={sidebarMode === "collapsible" ? "segment active" : "segment"}
              onClick={() => onSidebarModeChange("collapsible")}
            >
              {t("settingsTab.appearance.sidebarCollapsible", { defaultValue: "Collapsible" })}
            </button>
            <button
              type="button"
              role="radio"
              aria-checked={sidebarMode === "tabs"}
              className={sidebarMode === "tabs" ? "segment active" : "segment"}
              onClick={() => onSidebarModeChange("tabs")}
            >
              {t("settingsTab.appearance.sidebarTabs", { defaultValue: "Tabs" })}
            </button>
          </div>
        </div>
        <p className="help-text">
          <strong>{t("settingsTab.appearance.sidebarCollapsible", { defaultValue: "Collapsible" })}</strong>{" "}
          {t("settingsTab.appearance.sidebarCollapsibleHelp", {
            defaultValue:
              "lists each group's pages under it, one click per page.",
          })}{" "}
          <strong>{t("settingsTab.appearance.sidebarTabs", { defaultValue: "Tabs" })}</strong>{" "}
          {t("settingsTab.appearance.sidebarTabsHelp", {
            defaultValue:
              "keeps the sidebar compact: groups behave like single buttons that jump to their last-used tab, with a sub-tab bar above the content.",
          })}
        </p>
        <label className="check-row">
          <input
            type="checkbox"
            checked={sidebarKeepAllOpen}
            onChange={(event) => onSidebarKeepAllOpenChange(event.target.checked)}
          />
          {t("settingsTab.appearance.keepGroupsOpen", { defaultValue: "Keep all sidebar groups open" })}
        </label>
        <p className="help-text">
          {t("settingsTab.appearance.keepGroupsOpenHelp", {
            defaultValue:
              "Off by default: only the group you are working in stays open. Turn it on to keep every group expanded.",
          })}
        </p>
        <label className="check-row">
          <input
            type="checkbox"
            data-testid="show-experimental-tabs"
            checked={showExperimentalTabs}
            onChange={(event) => onShowExperimentalTabsChange?.(event.target.checked)}
          />
          {t("settingsTab.appearance.showExperimentalTabs", { defaultValue: "Show experimental tabs" })}
        </label>
        <p className="help-text">
          {t("settingsTab.appearance.showExperimentalTabsHelp", {
            defaultValue:
              "Off by default. Shows pages that are not finished yet in the sidebar. Turning it off only hides them from the sidebar.",
          })}
        </p>
        <div className="field">
          <span id="settings-ui-scale-label">
            {t("settingsTab.appearance.uiScaleAria", { defaultValue: "UI scale" })}
          </span>
          <div
            className="segmented"
            role="radiogroup"
            aria-labelledby="settings-ui-scale-label"
          >
            {UI_SCALES.map((scale) => (
              <button
                key={scale}
                type="button"
                role="radio"
                aria-checked={uiScale === scale}
                className={uiScale === scale ? "segment active" : "segment"}
                onClick={() => onUiScaleChange(scale)}
              >
                {Math.round(scale * 100)}%
              </button>
            ))}
          </div>
        </div>
        <p className="help-text">
          {t("settingsTab.appearance.uiScaleHelp", {
            defaultValue:
              "UI scale changes the app chrome density immediately. Media previews keep their own aspect-ratio sizing.",
          })}
        </p>
        <StrongBordersRow />
      </div>
    </Panel>
  );
}
