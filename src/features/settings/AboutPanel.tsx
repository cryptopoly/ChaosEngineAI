/** Settings > General > About (SHELL-24): the version, Check for updates and the terms in one card. */
import { useTranslation } from "react-i18next";
import { Panel } from "../../components/Panel";
import { TermsOfUseRow } from "../terms/TermsOfUse";
import type { TermsSettings } from "../terms/termsLogic";
import { UpdatesRow } from "./UpdatesPanel";

export function AboutPanel({
  appVersion,
  terms,
  onReadTerms,
  desktop,
}: {
  appVersion?: string;
  terms: TermsSettings | null | undefined;
  onReadTerms: () => void;
  /** Left out: the updater's own check (desktop app only). */
  desktop?: boolean;
}) {
  const { t } = useTranslation("common");
  return (
    <Panel
      title={t("settingsTab.about.title", { defaultValue: "About" })}
      subtitle={
        appVersion
          ? t("settingsTab.about.version", { defaultValue: "ChaosEngineAI {version}", version: appVersion })
          : undefined
      }
      className="settings-about-panel"
    >
      <div className="control-stack">
        <UpdatesRow desktop={desktop} />
        <TermsOfUseRow settings={terms} onRead={onReadTerms} />
      </div>
    </Panel>
  );
}
