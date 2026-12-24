import i18next from "i18next";
import { stopIdleModelProcesses, stopModelProcess } from "../api";
import { modelsPageRequest } from "../constants";
import { DashboardTab } from "../features/dashboard/DashboardTab";
import { firstRunPick } from "../features/dashboard/chatPick";
import type { AppTabContext } from "./context";

export function DashboardView({ ctx }: { ctx: AppTabContext }) {
  const { workspace, backendOnline, setError, refreshWorkspace, chatLibrary, setActiveTab } = ctx;
  // "Start here" until a usable chat model is on disk (or one is loaded); the library scan must have finished.
  const hasChatModel =
    workspace.libraryStatus === "scanning"
      ? undefined
      : Boolean(workspace.runtime.loadedModel) ||
        chatLibrary.some((item) => !item.broken && !item.path.startsWith("download://"));
  const { activeDownloads, handleDownloadModel } = ctx.models;
  const pick = hasChatModel === false ? firstRunPick(workspace.featuredModels ?? []) : null;
  const pickState = pick ? activeDownloads[pick.repo]?.state : undefined;
  return <DashboardTab
    system={workspace.system}
    recommendation={workspace.recommendation}
    runtime={workspace.runtime}
    activity={workspace.activity}
    backendOnline={backendOnline}
    hasChatModel={hasChatModel}
    onOpenModels={(area) => setActiveTab(modelsPageRequest(area))}
    firstRunPick={pick}
    firstRunPickDownloading={pickState === "downloading" || pickState === "completed"}
    onGetFirstRunPick={(repo) => {
      void handleDownloadModel(repo);
      setActiveTab(modelsPageRequest("chat"));
    }}
    onStopProcess={async (pid) => {
      setError(null);
      try {
        await stopModelProcess(pid);
      } catch (err) {
        setError(err instanceof Error ? err.message : i18next.t("common:actionErrors.processStop", { defaultValue: "Could not stop that process." }));
      }
      await refreshWorkspace();
    }}
    onStopIdleProcesses={async () => {
      setError(null);
      try {
        await stopIdleModelProcesses();
      } catch (err) {
        setError(err instanceof Error ? err.message : i18next.t("common:actionErrors.processesStop", { defaultValue: "Could not stop idle processes." }));
      }
      await refreshWorkspace();
    }}
  />;
}
