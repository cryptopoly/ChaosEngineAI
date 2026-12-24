import { useEffect, useState } from "react";
import { maskSecret } from "../../utils/secretMask";
import { useTranslation } from "react-i18next";
import { StatCard } from "../../components/StatCard";
import { ActionMenu } from "../../components/ActionMenu";
import { appConfirmAction } from "../../utils/appConfirm";
import { ModelLoadingProgress } from "../../components/ModelLoadingProgress";
import { busyEngineLines } from "../../utils/busyEngine";
import { busyText } from "../../utils/busyLabels";
import { clientModelName } from "./clientModelName";
import { ConnectPanel } from "./ConnectPanel";
import { confirmRestart } from "./restartConfirm";
import { RecentActivity } from "./RecentActivity";
import { PORT_MAX, PORT_MIN, usePortField } from "./usePortField";
import type { ModelEvent } from "./modelEvents";
import type { ServerTabProps } from "./ServerTab";
import "./server.css";

export interface ServerOverviewProps extends Omit<ServerTabProps, "showRemoteTest" | "testModelId" | "localHealthCurl" | "localModelsCurl" | "remoteHealthCurl" | "remoteModelsCurl" | "logEntries"> {
  recentEvents: ModelEvent[];
  onOpenActivity: () => void;
  copyText: (text: string) => void;
}

/** The Server page's Overview: status, API key, the connect line, warm models, stats and settings. */
export function ServerOverview({
  serverStatus,
  serverPort,
  localServerUrl,
  primaryLanUrl,
  primaryLanOrigin,
  remoteAccessActive,
  remoteAccessRequested,
  preferredPortUnavailable,
  apiKeyRequired,
  busyAction,
  busy,
  backendOnline,
  warmModels,
  serverLoading,
  requestsServed,
  activeConnections,
  engineLabel,
  activeGenerations,
  settingsDraft,
  apiToken,
  recentOrphanedWorkers,
  selectedServerOptionKey,
  onOpenModelSelector,
  onRestartServer,
  onStopServer,
  onLoadModel,
  onUnloadWarmModel,
  onSaveSettings,
  onSettingsDraftChange,
  onShowRemoteTestChange,
  onTestModelIdChange,
  recentEvents,
  onOpenActivity,
  copyText,
}: ServerOverviewProps) {
  const { t } = useTranslation("common");
  const [orphansDismissed, setOrphansDismissed] = useState(false);
  const [showApiToken, setShowApiToken] = useState(false);

  // Reset the local dismissal whenever a fresh batch of orphans arrives
  // (first PID in the list changes = new event), and auto-hide the banner
  // 12s after the latest batch so it behaves like a notification instead
  // of persistent state.
  const latestOrphanPid = recentOrphanedWorkers[0]?.pid;
  useEffect(() => {
    if (latestOrphanPid == null) return;
    setOrphansDismissed(false);
    const timer = window.setTimeout(() => setOrphansDismissed(true), 12_000);
    return () => window.clearTimeout(timer);
  }, [latestOrphanPid]);

  const maskedToken = apiToken ? maskSecret(apiToken) : null;
  // CHAT-3: Stop takes the whole backend down (chat, images, video, the API), so it lives in the More menu and asks.
  async function confirmStop() {
    const ok = await appConfirmAction(
      t("serverTab.stopConfirm.body", {
        defaultValue: "This stops the engine for the whole app: chat, images, video, music and this API go offline until it is started again.",
      }),
      "stop",
      {
        title: t("serverTab.stopConfirm.title", { defaultValue: "Stop the engine?" }),
        confirmLabel: t("serverTab.stopConfirm.confirm", { defaultValue: "Stop engine" }),
      },
    );
    if (ok) void onStopServer();
  }
  const loadingRef = serverLoading?.modelRef ?? null;
  const servedModel = warmModels.find((m) => m.active) ?? warmModels[0];
  const connectModel = servedModel ? clientModelName(servedModel) : "your-model-id";
  const port = usePortField(settingsDraft.preferredServerPort, (next) => onSettingsDraftChange((c) => ({ ...c, preferredServerPort: next })));

  return (
    <div className="server-main-col">
      <div className="server-status-strip">
        <div className="server-status-copy">
          <div className="server-status-heading">
            <span className={`badge ${serverStatus === "running" ? "success" : "warning"}`}>
              {(serverStatus === "running"
                ? t("serverFacts.running", { defaultValue: "Running" })
                : t("serverFacts.idle", { defaultValue: "Idle" })).toUpperCase()}
            </span>
            <h3>{localServerUrl}</h3>
          </div>
          {remoteAccessActive && primaryLanUrl && (
            <p className="mono-text muted-text">{primaryLanUrl}</p>
          )}
          {busyAction ? (
            <p className="busy-indicator"><span className="busy-dot" />{busyText(busyAction)}</p>
          ) : null}
          {busyEngineLines(t, activeGenerations).map((line) => (
            <p key={line} className="busy-indicator" role="status"><span className="busy-dot" />{line}</p>
          ))}
        </div>
        <div className="button-row server-actions">
          <button
            className="primary-button"
            type="button"
            onClick={() => onOpenModelSelector("server", selectedServerOptionKey)}
            disabled={busy || !backendOnline}
          >
            {t("serverTab.loadModel", { defaultValue: "Load model" })}
          </button>
          <button
            className="secondary-button"
            type="button"
            onClick={() => void confirmRestart().then((yes) => { if (yes) onRestartServer(); })}
            disabled={busy || !backendOnline}
          >
            {t("serverTab.restart", { defaultValue: "Restart" })}
          </button>
          <button
            className="secondary-button"
            type="button"
            onClick={() => { onTestModelIdChange(null); onShowRemoteTestChange(true); }}
          >
            {t("serverTab.test", { defaultValue: "Test commands" })}
          </button>
          <ActionMenu
            label={t("serverTab.moreActions", { defaultValue: "More server actions" })}
            items={[
              {
                id: "stop",
                label: t("serverTab.stopEngine", { defaultValue: "Stop engine…" }),
                danger: true,
                disabled: busy || !backendOnline,
                onSelect: () => void confirmStop(),
              },
            ]}
          />
        </div>
      </div>

      <div className="server-api-token-row">
        <div className="server-api-token-label">
          <strong>{t("serverTab.apiKey", { defaultValue: "API key" })}</strong>
          <small className="muted-text">
            {apiKeyRequired
              ? t("serverTab.apiKeyHint", { defaultValue: "Required as Authorization: Bearer … on every /v1 and /api call." })
              : t("serverFacts.keyNotRequired", { defaultValue: "Not required at the moment: a program that reaches this server can use it without the key." })}
          </small>
          <small className="muted-text">{t("serverTab.apiKeyAgentNote", { defaultValue: "Agents use a separate token, set under Settings > Integrations > Agent access." })}</small>
        </div>
        <div className="server-api-token-value">
          <span className="mono-text">
            {apiToken
              ? (showApiToken ? apiToken : maskedToken)
              : t("serverTab.waitingForBackend", { defaultValue: "(waiting for backend…)" })}
          </span>
          <div className="button-row">
            <button
              className="secondary-button"
              type="button"
              disabled={!apiToken}
              onClick={() => setShowApiToken((v) => !v)}
            >
              {showApiToken
                ? t("serverTab.hide", { defaultValue: "Hide" })
                : t("serverTab.reveal", { defaultValue: "Reveal" })}
            </button>
            <button
              className="secondary-button"
              type="button"
              disabled={!apiToken}
              onClick={() => apiToken && copyText(apiToken)}
            >
              {t("serverTab.copy", { defaultValue: "Copy" })}
            </button>
          </div>
        </div>
      </div>

      {remoteAccessActive || settingsDraft.allowRemoteConnections ? (
        <div className="callout warning server-warning-callout" role="note">
          <strong>{t("serverTab.lanWarning.title", { defaultValue: "Open to your network" })}</strong>
          <p>
            {t("serverTab.lanWarning.body", {
              defaultValue: "Anyone on your network who has the API key can use this server: chat with your models, load and unload them, and make files on this computer. Share the key only with people you trust.",
            })}
          </p>
          {!apiKeyRequired ? (
            <p>
              {t("serverTab.lanWarning.noKey", {
                defaultValue: "The API key is not required right now, so anyone on your network can use this server without it.",
              })}
            </p>
          ) : settingsDraft.allowRemoteConnections && !settingsDraft.requireApiAuth ? (
            <p>
              {t("serverFacts.keyOffBelow", {
                defaultValue: "With the network settings below, anyone on your network can use this server without the API key.",
              })}
            </p>
          ) : null}
        </div>
      ) : null}

      <ConnectPanel
        localServerUrl={localServerUrl}
        apiToken={apiToken}
        connectModel={connectModel}
        onCopy={copyText}
      />

      {recentOrphanedWorkers.length > 0 && !orphansDismissed ? (
        <div className="callout warning server-warning-callout">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start" }}>
            <strong>{t("serverTab.orphans.title", { defaultValue: "Orphaned backend workers were cleaned up" })}</strong>
            <button
              type="button"
              className="callout-dismiss-btn"
              onClick={() => setOrphansDismissed(true)}
              title={t("serverTab.orphans.dismiss", { defaultValue: "Dismiss" })}
              aria-label={t("serverTab.orphans.dismissAria", { defaultValue: "Dismiss orphan worker notification" })}
            >
              &times;
            </button>
          </div>
          <p>
            {t("serverTab.orphans.body", {
              count: recentOrphanedWorkers.length,
              defaultValue: "{count, plural, one {ChaosEngineAI recently found and terminated # untracked worker left behind by an older load or crash.} other {ChaosEngineAI recently found and terminated # untracked workers left behind by an older load or crash.}}",
            })}
          </p>
          <p className="mono-text muted-text">
            {recentOrphanedWorkers
              .slice(0, 4)
              .map((worker) => `${worker.label} pid ${worker.pid} (${worker.action})`)
              .join(" · ")}
          </p>
        </div>
      ) : null}

      {(() => {
        if (warmModels.length === 0) {
          return null;
        }
        return (
          <div className="warm-pool-list">
            {warmModels.map((w) => {
              const isLoading = loadingRef === w.ref;
              const badgeClass = w.active ? "success" : isLoading ? "accent" : "muted";
              const badgeLabel = w.active
                ? t("serverTab.badgeActive", { defaultValue: "ACTIVE" })
                : isLoading
                  ? t("serverTab.badgeLoading", { defaultValue: "LOADING" })
                  : t("serverTab.badgeWarm", { defaultValue: "WARM" });
              const modelName = clientModelName(w);
              return (
                <div key={w.ref} className={`warm-pool-row${w.active ? " active" : ""}${isLoading ? " loading" : ""}`}>
                  <div className="row-meta">
                    <div className="row-meta-head">
                      <span className={`badge ${badgeClass}`}>{badgeLabel}</span>
                      <h4>{w.name}</h4>
                      <small className="row-engine">{w.engine}</small>
                    </div>
                    <div className="row-endpoint">
                      <p className="mono-text">{localServerUrl}</p>
                      <p className="mono-text muted-text">{t("serverTab.modelIdLabel", { ref: modelName, defaultValue: "model id: {ref}" })}</p>
                      <button
                        className="secondary-button"
                        type="button"
                        onClick={() => copyText(modelName)}
                      >
                        {t("serverTab.copy", { defaultValue: "Copy" })}
                      </button>
                    </div>
                    {isLoading && serverLoading ? (
                      <ModelLoadingProgress loading={serverLoading} />
                    ) : null}
                  </div>
                  <div className="row-actions button-row">
                    <button
                      className="primary-button"
                      type="button"
                      disabled={w.active || busy || !backendOnline}
                      onClick={() => void onLoadModel({ modelRef: w.ref, modelName: w.name, source: "warm-pool" })}
                    >
                      {t("serverTab.activate", { defaultValue: "Activate" })}
                    </button>
                    <button
                      className="secondary-button"
                      type="button"
                      disabled={busy || !backendOnline}
                      onClick={() => void onUnloadWarmModel(w.ref)}
                    >
                      {t("serverTab.unload", { defaultValue: "Unload" })}
                    </button>
                    <button
                      className="secondary-button"
                      type="button"
                      onClick={() => { onTestModelIdChange(modelName); onShowRemoteTestChange(true); }}
                    >
                      {t("serverTab.test", { defaultValue: "Test commands" })}
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        );
      })()}

      <div className="stat-grid server-stat-grid">
        <StatCard
          label={t("serverTab.stat.active", { defaultValue: "Active" })}
          value={warmModels.find((m) => m.active)?.name ?? t("serverTab.stat.none", { defaultValue: "None" })}
          hint={busyText(engineLabel)}
        />
        <StatCard
          label={t("serverTab.stat.warmPool", { defaultValue: "Warm pool" })}
          value={String(warmModels.length)}
          hint={t("serverTab.stat.warmCount", { count: warmModels.filter((m) => m.warm && !m.active).length, defaultValue: "{count} warm" })}
        />
        <StatCard
          label={t("serverTab.stat.lan", { defaultValue: "LAN" })}
          value={remoteAccessActive
            ? t("serverTab.stat.lanEnabled", { defaultValue: "Enabled" })
            : t("serverTab.stat.lanLocalOnly", { defaultValue: "Local only" })}
          hint={
            remoteAccessRequested && !remoteAccessActive
              ? t("serverTab.stat.restartToEnableLan", { defaultValue: "Restart to enable LAN" })
              : remoteAccessActive
                ? primaryLanOrigin ?? "0.0.0.0"
                : t("serverTab.stat.localhost", { defaultValue: "Localhost" })
          }
        />
        <StatCard
          label={t("serverTab.stat.requests", { defaultValue: "Requests" })}
          value={String(requestsServed)}
          hint={t("serverTab.stat.activeConnections", { count: activeConnections, defaultValue: "{count} active" })}
        />
      </div>

      <section className="server-network-card" aria-labelledby="server-network-title">
        <div className="server-network-card__head">
          <h3 id="server-network-title">{t("serverTab.network.title", { defaultValue: "Network" })}</h3>
          <small className="muted-text">
            {t("serverTab.network.inUse", { port: serverPort, defaultValue: "Serving on port {port}" })}
            {preferredPortUnavailable
              ? ` · ${t("serverTab.stat.portRestartPending", { defaultValue: "Restart to use the preferred port" })}`
              : ""}
          </small>
        </div>
        <div className="server-settings-row">
          <label>
            {t("serverTab.settings.port", { defaultValue: "Port" })}
            <input
              className="text-input"
              type="number"
              min={PORT_MIN}
              max={PORT_MAX}
              disabled={busy}
              value={port.text}
              aria-invalid={!port.usable}
              aria-describedby={port.usable ? undefined : "server-port-note"}
              onChange={(event) => port.type(event.target.value)}
              onBlur={port.leave}
            />
            {port.usable ? null : (
              <small id="server-port-note" className="server-network-card__warn" role="status">
                {t("serverFacts.portRange", { min: String(PORT_MIN), max: String(PORT_MAX), defaultValue: "A port from {min} to {max}." })}
              </small>
            )}
          </label>
          <div className="server-network-card__lan">
            <label className="check-row">
              <input
                type="checkbox"
                checked={settingsDraft.allowRemoteConnections}
                disabled={busy}
                onChange={(event) => onSettingsDraftChange((c) => ({ ...c, allowRemoteConnections: event.target.checked }))}
              />
              {t("serverTab.settings.lanAccess", { defaultValue: "LAN access" })}
            </label>
            <small className={settingsDraft.allowRemoteConnections ? "server-network-card__warn" : "muted-text"}>
              {t("serverTab.network.lanHint", { defaultValue: "Opens this server to other devices on your network: keep the API key on." })}
            </small>
          </div>
          <label
            className="check-row"
            title={t("serverTab.settings.requireApiAuthTooltip", { defaultValue: "Turn off to let other programs (a web chat front end, curl, other apps) use /api and /v1 without the API key. Leave on for local-only use." })}
          >
            <input
              type="checkbox"
              checked={settingsDraft.requireApiAuth}
              disabled={busy}
              onChange={(event) => onSettingsDraftChange((c) => ({ ...c, requireApiAuth: event.target.checked }))}
            />
            {t("serverTab.settings.requireApiToken", { defaultValue: "Require the API key" })}
          </label>
          <button
            className="secondary-button"
            type="button"
            onClick={() => void onSaveSettings()}
            disabled={busy || !backendOnline || !port.usable}
          >
            {t("serverTab.network.save", { defaultValue: "Save network settings" })}
          </button>
        </div>
      </section>
      <RecentActivity events={recentEvents} onOpenActivity={onOpenActivity} />
    </div>
  );
}
