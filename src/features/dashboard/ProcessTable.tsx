import { useTranslation } from "react-i18next";
import { Disclosure } from "../../components/Disclosure";
import { number } from "../../utils/format";
import type { SystemStats } from "../../types";
import { appConfirmAction } from "../../utils/appConfirm";

type RunningProcess = SystemStats["runningLlmProcesses"][number];

/** A model process this backend started that serves nothing: stale, safe to stop. Another backend's workers
 *  (a second copy of the app, a dev server) are listed without a Stop button: this backend may not stop them. */
export function isStopCandidate(process: RunningProcess): boolean {
  return process.owner === "ChaosEngineAI" && process.ownedHere !== false && !process.modelStatus && process.kind !== "backend";
}

export interface ProcessTableProps {
  processes: RunningProcess[];
  /** Parked warm models; with any, "Stop idle" is offered even when no process row is stale. */
  warmModelCount: number;
  onStopProcess?: (pid: number) => void | Promise<void>;
  onStopIdleProcesses?: () => void | Promise<void>;
}

/**
 * The Dashboard's model process table (moved out of DashboardTab, UX declutter phase 8). With no process
 * running and nothing to stop, the empty table sits closed under a "Model processes" disclosure.
 */
export function ProcessTable({ processes, warmModelCount, onStopProcess, onStopIdleProcesses }: ProcessTableProps) {
  const { t } = useTranslation("dashboard");
  const offerStopIdle = Boolean(onStopIdleProcesses) && (warmModelCount > 0 || processes.some(isStopCandidate));

  const table = (
    <div className="data-table compact-table process-table">
      <div className="table-row table-head">
        <span>{t("liveStats.processes.name")}</span>
        <span>{t("liveStats.processes.owner")}</span>
        <span>{t("liveStats.processes.memory")}</span>
        <span>{t("liveStats.processes.cpu")}</span>
        <span>
          {offerStopIdle && onStopIdleProcesses ? (
            <button
              type="button"
              className="secondary-button small-button"
              title={t("liveStats.processes.stopIdleHint", {
                defaultValue: "Unload parked models and stop every model process that is not serving the loaded model.",
              })}
              onClick={() => void onStopIdleProcesses()}
            >
              {t("liveStats.processes.stopIdle", { defaultValue: "Stop idle" })}
            </button>
          ) : null}
        </span>
      </div>
      <div className="data-table-body">
        {processes.length ? (
          processes.map((process) => (
            <div className="table-row" key={process.pid}>
              <div className="process-name-cell">
                <div className="process-name-line">
                  <strong>{process.name}</strong>
                  {process.modelStatus ? (
                    <span className={`badge ${process.modelStatus === "active" ? "success" : "muted"} process-status-badge`}>
                      {process.modelStatus === "active"
                        ? t("liveStats.processes.active")
                        : t("liveStats.processes.warm")}
                    </span>
                  ) : null}
                </div>
                {process.modelName ? <small className="process-model-name">{process.modelName}</small> : null}
              </div>
              <span>
                <span className={`badge ${process.owner === "ChaosEngineAI" ? "accent" : "muted"}`}>
                  {process.owner ?? t("liveStats.processes.system")}
                </span>
              </span>
              <span>{t("liveStats.processes.memoryGb", { value: number(process.memoryGb, 2) })}</span>
              <span>{t("liveStats.processes.cpuPercent", { value: number(process.cpuPercent, 0) })}</span>
              <span>
                {isStopCandidate(process) && onStopProcess ? (
                  <button
                    type="button"
                    className="secondary-button small-button"
                    title={t("liveStats.processes.stopHint", {
                      defaultValue: "Not serving the loaded model. Stop it to free its memory.",
                    })}
                    onClick={() => {
                      void appConfirmAction(
                        t("liveStats.processes.stopConfirm", { defaultValue: "Stop this process and free its memory?" }),
                        "stop",
                      ).then((yes) => {
                        if (yes) void onStopProcess(process.pid);
                      });
                    }}
                  >
                    {t("liveStats.processes.stop", { defaultValue: "Stop" })}
                  </button>
                ) : null}
              </span>
            </div>
          ))
        ) : (
          <div className="empty-state small-empty">
            <p>{t("liveStats.processes.empty")}</p>
          </div>
        )}
      </div>
    </div>
  );

  if (processes.length || offerStopIdle) return table;
  return (
    <div className="dashboard-process-disclosure">
      <Disclosure
        id="dashboard-processes"
        title={t("liveStats.processes.title", { defaultValue: "Model processes" })}
        summary={t("liveStats.processes.noneRunning", { defaultValue: "None running" })}
      >
        {table}
      </Disclosure>
    </div>
  );
}
