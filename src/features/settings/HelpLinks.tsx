/**
 * The guide, what is new and where to report a problem (Settings > General > About), and how to remove the app
 * (Settings > Storage). They open in the system browser.
 */
import type { ReactNode } from "react";
import { useTranslation } from "react-i18next";

const REPO = "https://github.com/cryptopoly/ChaosEngineAI";
const HELP_URLS = {
  guide: `${REPO}/blob/main/docs/index.md`,
  whatIsNew: `${REPO}/releases/latest`,
  report: `${REPO}/issues`,
  remove: `${REPO}/blob/main/docs/getting-started/installation.md#remove-chaosengineai`,
};

type OpenUrl = (url: string) => void;

function HelpLink({ to, onOpen, children }: { to: keyof typeof HELP_URLS; onOpen: OpenUrl; children: ReactNode }) {
  const url = HELP_URLS[to];
  return (
    <a
      className="link-button"
      href={url}
      target="_blank"
      rel="noopener noreferrer"
      onClick={(event) => { event.preventDefault(); onOpen(url); }}
    >
      {children}
    </a>
  );
}

export function HelpRow({ onOpen }: { onOpen: OpenUrl }) {
  const { t } = useTranslation("common");
  return (
    <div className="settings-about-row">
      <h3>{t("settingsTab.help.title", { defaultValue: "Help" })}</h3>
      <p className="help-text">
        {t("settingsTab.help.subtitle", { defaultValue: "These pages open in your browser. The guide is in English." })}
      </p>
      <div className="button-row settings-help-links">
        <HelpLink to="guide" onOpen={onOpen}>{t("settingsTab.help.guide", { defaultValue: "Guide" })}</HelpLink>
        <HelpLink to="whatIsNew" onOpen={onOpen}>{t("settingsTab.help.whatIsNew", { defaultValue: "What is new" })}</HelpLink>
        <HelpLink to="report" onOpen={onOpen}>{t("settingsTab.help.report", { defaultValue: "Report a problem" })}</HelpLink>
      </div>
    </div>
  );
}

export function RemoveAppLink({ onOpen }: { onOpen: OpenUrl }) {
  const { t } = useTranslation("common");
  return (
    <p className="help-text">
      <HelpLink to="remove" onOpen={onOpen}>
        {t("settingsTab.help.remove", { defaultValue: "How to remove ChaosEngineAI and its files" })}
      </HelpLink>
    </p>
  );
}
