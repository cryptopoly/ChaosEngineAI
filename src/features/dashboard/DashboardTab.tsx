import { busyText } from "../../utils/busyLabels";
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import type { TFunction } from "i18next";
import { Panel } from "../../components/Panel";
import { ProgressRow } from "../../components/ProgressRow";
import { StatCard } from "../../components/StatCard";
import { number } from "../../utils/format";
import { busyEngineLines } from "../../utils/busyEngine";
import type { ModelsArea } from "../../components/models/modelEntry";
import type { ActivityItem, Recommendation, RuntimeStatus, SystemStats } from "../../types";
import { hasDedicatedGpu, pickSummary, type FirstRunPick } from "./chatPick";
import { ProcessTable } from "./ProcessTable";
import { StartHereCard } from "./StartHereCard";
import "./dashboard.css";

/** "Now" for the last minute, then "2 min ago", "3 hr ago" in the app's language (SHELL-17). */
export function activityTimeLabel(item: ActivityItem, t: TFunction, locale: string, nowMs: number): string {
  if (typeof item.at !== "number") {
    return item.time === "Now" ? t("activityFeed.now", { defaultValue: "Now" }) : item.time;
  }
  const seconds = Math.max(0, Math.round(nowMs / 1000 - item.at));
  if (seconds < 60) return t("activityFeed.now", { defaultValue: "Now" });
  const format = new Intl.RelativeTimeFormat(locale || "en", { numeric: "auto", style: "short" });
  if (seconds < 3600) return format.format(-Math.floor(seconds / 60), "minute");
  if (seconds < 86400) return format.format(-Math.floor(seconds / 3600), "hour");
  return format.format(-Math.floor(seconds / 86400), "day");
}

export interface DashboardTabProps {
  system: SystemStats;
  recommendation: Recommendation;
  runtime: RuntimeStatus;
  activity: ActivityItem[];
  backendOnline: boolean;
  /** A chat model is on disk; without one the Dashboard opens on "Start here". Omitted: not shown. */
  hasChatModel?: boolean;
  /** Open one area's Models page. */
  onOpenModels?: (area: ModelsArea) => void;
  /** First run: the catalogue's quality-ranked chat pick for this computer (SHELL-16), and getting it. */
  firstRunPick?: FirstRunPick | null;
  firstRunPickDownloading?: boolean;
  onGetFirstRunPick?: (repo: string) => void;
  /** Stop one leftover model process (not the loaded model's). */
  onStopProcess?: (pid: number) => void | Promise<void>;
  /** Stop parked warm models and every model process nothing is using. */
  onStopIdleProcesses?: () => void | Promise<void>;
}

export function DashboardTab({
  system, recommendation, runtime, activity, backendOnline, hasChatModel, onOpenModels, onStopProcess,
  onStopIdleProcesses, firstRunPick, firstRunPickDownloading, onGetFirstRunPick,
}: DashboardTabProps) {
  const { t, i18n } = useTranslation("dashboard");
  const { t: tCommon } = useTranslation("common");
  // SHELL-18: when the backend stops, the figures are its last ones; say when they were read and dim them.
  const [lastUpdated, setLastUpdated] = useState<number | null>(null);
  useEffect(() => {
    if (backendOnline) setLastUpdated(Date.now());
  }, [backendOnline, system]);
  const stale = !backendOnline && lastUpdated !== null;
  const busyLines = busyEngineLines(tCommon, system.activeGenerations);
  const warmModels = runtime.warmModels ?? [];
  const activeReq = runtime.activeRequests ?? 0;
  const servedReq = runtime.requestsServed ?? 0;
  const memPressure = system.memoryPressurePercent ?? 0;
  const compressedGb = system.compressedMemoryGb ?? 0;
  const swapGb = system.swapUsedGb ?? 0;
  const diskFree = system.diskFreeGb;
  const diskTotal = system.diskTotalGb;
  const battery = system.battery;
  const bestFit = recommendation.bestFit ?? null;
  const gpu = hasDedicatedGpu(system);
  const headroom = recommendation.headroomPercent;
  // First run: "Start here" offers the ranked chat pick and the Models pages, and Hardware Fit, which would only
  // say no model is loaded, is left out until a chat model is on disk (SHELL-16).
  const startHere = backendOnline && hasChatModel === false;

  return (
    <div className="content-grid dashboard-page">
      {startHere ? (
        <StartHereCard
          onOpenModels={onOpenModels}
          pick={firstRunPick}
          pickDownloading={firstRunPickDownloading}
          onGetPick={onGetFirstRunPick}
        />
      ) : null}
      <Panel
        title={t("liveStats.title")}
        subtitle={stale
          ? t("liveStats.lastUpdated", {
            defaultValue: "The backend is not answering. Last updated {time}.",
            time: new Date(lastUpdated).toLocaleTimeString(i18n.language, { hour: "2-digit", minute: "2-digit" }),
          })
          : t("liveStats.subtitle")}
        className={`span-2${stale ? " dashboard-stats--stale" : ""}`}
      >
        <div className="stat-grid dashboard-stat-grid">
          <StatCard
            label={t("liveStats.runtimeEngine")}
            value={busyText(runtime.engineLabel)}
            hint={[runtime.loadedModel?.name, ...busyLines].filter(Boolean).join(" · ") || t("liveStats.noModelLoaded")}
          />
          <StatCard
            label={t("liveStats.inferenceActivity")}
            value={t("liveStats.activeCount", { count: activeReq })}
            hint={t("liveStats.totalServed", { count: servedReq })}
          />
          <StatCard
            label={t("liveStats.warmPool")}
            value={t("liveStats.warmModelCount", { count: warmModels.length })}
            hint={warmModels.length > 0 ? warmModels.map((w) => w.name).join(" · ") : t("liveStats.noWarmModels")}
          />
          {diskFree !== undefined && diskTotal ? (
            <StatCard
              label={t("liveStats.modelDisk")}
              value={t("liveStats.diskFree", { value: number(diskFree, 2) })}
              hint={t("liveStats.diskTotal", { value: number(diskTotal, 2) })}
            />
          ) : (
            <StatCard
              label={t("liveStats.spareHeadroom")}
              value={t("liveStats.spareHeadroomValue", { value: number(system.spareHeadroomGb, 2) })}
              hint={headroom != null ? t("liveStats.workingHeadroom", { value: number(headroom, 0) }) : ""}
            />
          )}
        </div>
        <div className="panel-grid">
          <div className="stack">
            <ProgressRow
              label={t("liveStats.memoryInUse")}
              value={system.usedMemoryGb}
              max={system.totalMemoryGb}
              valueLabel={t("liveStats.memoryUsedLabel", {
                used: number(system.usedMemoryGb, 2),
                total: number(system.totalMemoryGb, 2),
              })}
            />
            <ProgressRow
              label={t("liveStats.memoryPressure")}
              value={memPressure}
              valueLabel={
                compressedGb > 0
                  ? t("liveStats.memoryPressureCompressed", {
                      value: number(memPressure, 0),
                      compressed: number(compressedGb, 2),
                    })
                  : t("liveStats.memoryPressureLabel", { value: number(memPressure, 0) })
              }
            />
            {swapGb > 0.01 ? (
              <ProgressRow
                label={t("liveStats.swapUsage")}
                value={swapGb}
                max={Math.max(system.swapTotalGb ?? swapGb, swapGb, 0.01)}
                valueLabel={
                  system.swapTotalGb
                    ? t("liveStats.swapLabelWithTotal", {
                        used: number(swapGb, 2),
                        total: number(system.swapTotalGb, 2),
                      })
                    : t("liveStats.swapLabel", { used: number(swapGb, 2) })
                }
              />
            ) : null}
            <ProgressRow
              label={t("liveStats.cpuLoad")}
              value={system.cpuUtilizationPercent}
              valueLabel={t("liveStats.cpuLabel", { value: number(system.cpuUtilizationPercent, 0) })}
            />
            {battery ? (
              <div className={`battery-card${battery.powerSource === "Battery" && battery.percent < 20 ? " battery-card--low" : ""}`}>
                <div className="battery-card-header">
                  <span className="eyebrow">{t("liveStats.battery.eyebrow")}</span>
                  <span className={`badge ${battery.powerSource === "AC" ? "success" : battery.percent < 20 ? "warning" : "muted"}`}>
                    {battery.powerSource === "AC"
                      ? battery.charging
                        ? t("liveStats.battery.charging")
                        : t("liveStats.battery.acPower")
                      : t("liveStats.battery.onBattery")}
                  </span>
                </div>
                <div className="battery-card-bar">
                  <div
                    className="battery-card-fill"
                    style={{ width: `${battery.percent}%` }}
                  />
                </div>
                <div className="battery-card-footer">
                  <strong>{battery.percent}%</strong>
                  {battery.powerSource === "Battery" ? (
                    <small>{t("liveStats.battery.lowNotice")}</small>
                  ) : null}
                </div>
              </div>
            ) : null}
          </div>
          <ProcessTable
            processes={system.runningLlmProcesses}
            warmModelCount={warmModels.length}
            onStopProcess={onStopProcess}
            onStopIdleProcesses={onStopIdleProcesses}
          />
        </div>
      </Panel>

      {startHere ? null : <Panel
        title={t("hardwareFit.title")}
        subtitle={bestFit ? t("bestFit.subtitle", { defaultValue: "The catalogue's best fit for this computer, judged as on the Models page." }) : t("hardwareFit.subtitle")}
      >
        {bestFit ? (
          <div className="callout dashboard-best-fit">
            <span className="badge accent">{t("bestFit.badge", { defaultValue: "Best fit for this computer" })}</span>
            <h3>{bestFit.name}</h3>
            <p>{pickSummary(bestFit, gpu, t)}</p>
            {onOpenModels ? (
              <div className="button-row">
                <button className="secondary-button" type="button" onClick={() => onOpenModels("chat")}>
                  {bestFit.availableLocally
                    ? t("bestFit.openModels", { defaultValue: "Open Chat Models" })
                    : t("bestFit.seeInModels", { defaultValue: "See it in Chat Models" })}
                </button>
              </div>
            ) : null}
          </div>
        ) : (
          <div className="callout">
            <span className="badge accent">{t("hardwareFit.recommendedTarget")}</span>
            <h3>
              {recommendation.titleKey
                ? t(recommendation.titleKey, { ...(recommendation.payload ?? {}), defaultValue: recommendation.title })
                : recommendation.title}
            </h3>
            <p>
              {recommendation.detailKey
                ? t(recommendation.detailKey, { ...(recommendation.payload ?? {}), defaultValue: recommendation.detail })
                : recommendation.detail}
            </p>
          </div>
        )}
        {headroom != null ? (
          <ProgressRow
            label={t("liveStats.headroomFor", { target: recommendation.targetModel })}
            value={Math.max(0, headroom)}
            valueLabel={t("liveStats.headroomLabel", { value: headroom })}
          />
        ) : null}
        <div className="callout quiet">
          <h3>{t("hardwareFit.currentRuntime")}</h3>
          <p>
            {runtime.loadedModel
              ? t("hardwareFit.modelLoadedVia", {
                  model: runtime.loadedModel.name,
                  engine: busyText(runtime.engineLabel),
                })
              : t("hardwareFit.noModelHint")}
          </p>
        </div>
      </Panel>}

      <Panel
        title={t("activityFeed.title")}
        subtitle={t("activityFeed.subtitle")}
        className={startHere ? "dashboard-feed span-2" : "dashboard-feed"}
      >
        <div className="list scrollable-list">
          {activity.map((item, idx) => {
            const localTitle = item.titleKey
              ? t(item.titleKey, { ...(item.payload ?? {}), defaultValue: item.title })
              : item.title;
            const localDetail = item.detailKey
              ? t(item.detailKey, { ...(item.payload ?? {}), defaultValue: item.detail })
              : item.detail;
            const localTime = activityTimeLabel(item, t, i18n.language, Date.now());
            return (
              <div className="list-row" key={`${idx}-${item.title}`}>
                <div>
                  <strong>{localTitle}</strong>
                  <p>{localDetail}</p>
                </div>
                <span className="badge muted">{localTime}</span>
              </div>
            );
          })}
        </div>
      </Panel>
    </div>
  );
}
