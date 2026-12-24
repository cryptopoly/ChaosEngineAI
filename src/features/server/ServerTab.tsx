import { useRef, useState } from "react";
import { useDialogFocus } from "../../hooks/useDialogFocus";
import { useTranslation } from "react-i18next";
import { RevealSecretButton } from "../../components/RevealSecretButton";
import { maskSecretsIn } from "../../utils/secretMask";
import { backdropDismiss } from "../../utils/backdropDismiss";
import { PageHeaderActions } from "../../components/PageHeaderActions";
import { Panel } from "../../components/Panel";
import type { ActiveGeneration, LogEntry, ModelLoadingState, OrphanedWorker, WarmModel } from "../../types";
import type { SettingsDraft } from "../../types/chat";
import type { LoadModelRequest } from "../chat/turnPayload";
import { useModelEvents } from "../../hooks/useModelEvents";
import { ServerActivity } from "./ServerActivity";
import { ServerOverview } from "./ServerOverview";
import { useServerView, type ServerViewId } from "./serverView";
import { tabKeyTarget } from "../../utils/keyboard";

export interface ServerTabProps {
  serverStatus: "running" | "idle";
  serverPort: number;
  localServerUrl: string;
  primaryLanUrl: string | null;
  primaryLanOrigin: string | null;
  remoteAccessActive: boolean;
  remoteAccessRequested: boolean;
  preferredPortUnavailable: boolean;
  /** Whether the server asks for the API key now: the saved setting, not the one being edited. */
  apiKeyRequired: boolean;
  busyAction: string | null;
  busy: boolean;
  backendOnline: boolean;
  warmModels: WarmModel[];
  serverLoading: ModelLoadingState | null;
  requestsServed: number;
  activeConnections: number;
  engineLabel: string;
  /** Image, video or music runs in flight: the API reads "idle" while one holds the GPU. */
  activeGenerations?: ActiveGeneration[];
  settingsDraft: SettingsDraft;
  /** Plain log lines, newest first (the old Logs page); shown under Activity. */
  logEntries: LogEntry[];
  showRemoteTest: boolean;
  testModelId: string | null;
  apiToken: string | null;
  localHealthCurl: string;
  localModelsCurl: string;
  remoteHealthCurl: string | null;
  remoteModelsCurl: string | null;
  recentOrphanedWorkers: OrphanedWorker[];
  selectedServerOptionKey: string | undefined;
  onOpenModelSelector: (action: "chat" | "server" | "thread", preselectedKey?: string) => void;
  onRestartServer: () => void;
  onStopServer: () => void;
  onLoadModel: (payload: LoadModelRequest) => void;
  onUnloadWarmModel: (ref: string) => void;
  onSaveSettings: () => void;
  onSettingsDraftChange: React.Dispatch<React.SetStateAction<SettingsDraft>>;
  onShowRemoteTestChange: (show: boolean) => void;
  onTestModelIdChange: (id: string | null) => void;
}

const VIEWS: ServerViewId[] = ["overview", "activity"];

/** The Server page: Overview (status, connect, warm models, settings) and Activity (model events and log lines). */
export function ServerTab(props: ServerTabProps) {
  const {
    backendOnline,
    localServerUrl,
    apiToken,
    logEntries,
    showRemoteTest,
    testModelId,
    localHealthCurl,
    localModelsCurl,
    remoteHealthCurl,
    remoteModelsCurl,
    remoteAccessActive,
    onShowRemoteTestChange,
  } = props;
  const { t } = useTranslation("common");
  const [view, setView] = useServerView();
  // The test commands carry the key; it is masked on screen until Reveal, and Copy copies the real command.
  const [revealKey, setRevealKey] = useState(false);
  const shown = (command: string) => (revealKey ? command : maskSecretsIn(command, [apiToken]));
  const feed = useModelEvents(backendOnline);
  const testModalRef = useRef<HTMLDivElement | null>(null);
  useDialogFocus(testModalRef, { active: showRemoteTest, onEscape: () => onShowRemoteTestChange(false) });

  function copyText(text: string) {
    void navigator.clipboard.writeText(text);
  }

  const viewLabel = (id: ServerViewId) =>
    id === "overview"
      ? t("serverActivity.views.overview", { defaultValue: "Overview" })
      : t("serverActivity.views.activity", { defaultValue: "Activity" });

  return (
    <div className="content-grid">
      <Panel className="span-2">
        {/* The page's view switch sits beside its title in the workspace header. */}
        <PageHeaderActions>
          <div className="segmented server-view-switch" role="tablist" aria-label={t("serverActivity.views.label", { defaultValue: "Server views" })}>
            {VIEWS.map((id, index) => (
              <button
                key={id}
                type="button"
                role="tab"
                id={`server-view-${id}`}
                aria-selected={view === id}
                aria-controls="server-view-panel"
                tabIndex={view === id ? 0 : -1}
                className={`segment${view === id ? " active" : ""}`}
                onClick={() => setView(id)}
                onKeyDown={(event) => {
                  const next = tabKeyTarget(index, VIEWS.length, event.key);
                  if (next === null) return;
                  event.preventDefault();
                  setView(VIEWS[next]);
                  event.currentTarget.parentElement?.querySelectorAll<HTMLElement>('[role="tab"]')[next]?.focus();
                }}
              >
                {viewLabel(id)}
              </button>
            ))}
          </div>
        </PageHeaderActions>
        <div className="server-layout" id="server-view-panel" role="tabpanel" aria-labelledby={`server-view-${view}`}>
          {view === "activity" ? (
            <ServerActivity feed={feed} logEntries={logEntries} onCopy={copyText} />
          ) : (
            <ServerOverview
              {...props}
              recentEvents={feed.events}
              onOpenActivity={() => setView("activity")}
              copyText={copyText}
            />
          )}
        </div>
      </Panel>

      {showRemoteTest ? (
        <div className="modal-overlay" {...backdropDismiss(() => onShowRemoteTestChange(false))}>
          <div ref={testModalRef} className="modal-content" role="dialog" aria-modal="true" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <h3>{t("serverTab.testModal.title", { defaultValue: "API test commands" })}</h3>
              <p>
                {t("serverTab.testModal.subtitle", { defaultValue: "Copy these commands to test the server from a terminal." })}
                {testModelId ? ` ${t("serverTab.testModal.preFilledFor", { id: testModelId, defaultValue: "Pre-filled for {id}." })}` : ""}
              </p>
              {apiToken ? <RevealSecretButton revealed={revealKey} onToggle={() => setRevealKey((v) => !v)} /> : null}
            </div>
            <div className="modal-body">
              <div className="server-command-list">
                <div className="server-command">
                  <div className="server-command-header">
                    <strong>{t("serverTab.testModal.healthCheck", { defaultValue: "Health check" })}</strong>
                    <button className="secondary-button" type="button" onClick={() => copyText(localHealthCurl)}>{t("serverTab.copy", { defaultValue: "Copy" })}</button>
                  </div>
                  <p className="mono-text">{shown(localHealthCurl)}</p>
                </div>
                <div className="server-command">
                  <div className="server-command-header">
                    <strong>{t("serverTab.testModal.listModels", { defaultValue: "List models" })}</strong>
                    <button className="secondary-button" type="button" onClick={() => copyText(localModelsCurl)}>{t("serverTab.copy", { defaultValue: "Copy" })}</button>
                  </div>
                  <p className="mono-text">{shown(localModelsCurl)}</p>
                </div>
                {testModelId ? (() => {
                  const authFlag = apiToken
                    ? ` -H 'Authorization: Bearer ${apiToken}'`
                    : " -H 'Authorization: Bearer <chaosengine-api-token>'";
                  const cmd = `curl -sS ${localServerUrl}/chat/completions -H 'Content-Type: application/json'${authFlag} -d '{"model":"${testModelId}","messages":[{"role":"user","content":"Hello"}]}'`;
                  return (
                    <div className="server-command">
                      <div className="server-command-header">
                        <strong>{t("serverTab.testModal.chatCompletion", { id: testModelId, defaultValue: "Chat completion ({id})" })}</strong>
                        <button className="secondary-button" type="button" onClick={() => copyText(cmd)}>{t("serverTab.copy", { defaultValue: "Copy" })}</button>
                      </div>
                      <p className="mono-text">{shown(cmd)}</p>
                    </div>
                  );
                })() : null}
                {remoteAccessActive && remoteHealthCurl ? (
                  <>
                    <div className="server-command">
                      <div className="server-command-header">
                        <strong>{t("serverTab.testModal.remoteHealth", { defaultValue: "Remote health" })}</strong>
                        <button className="secondary-button" type="button" onClick={() => copyText(remoteHealthCurl)}>{t("serverTab.copy", { defaultValue: "Copy" })}</button>
                      </div>
                      <p className="mono-text">{shown(remoteHealthCurl)}</p>
                    </div>
                    {remoteModelsCurl ? (
                      <div className="server-command">
                        <div className="server-command-header">
                          <strong>{t("serverTab.testModal.remoteModels", { defaultValue: "Remote models" })}</strong>
                          <button className="secondary-button" type="button" onClick={() => copyText(remoteModelsCurl)}>{t("serverTab.copy", { defaultValue: "Copy" })}</button>
                        </div>
                        <p className="mono-text">{shown(remoteModelsCurl)}</p>
                      </div>
                    ) : null}
                  </>
                ) : null}
              </div>
            </div>
            <div className="modal-footer">
              <button className="secondary-button" type="button" onClick={() => onShowRemoteTestChange(false)}>{t("serverTab.testModal.close", { defaultValue: "Close" })}</button>
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}
