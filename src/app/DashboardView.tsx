import i18next from "i18next";
import { stopIdleModelProcesses, stopModelProcess } from "../api";
import { modelsPageRequest } from "../constants";
import { DashboardTab } from "../features/dashboard/DashboardTab";
import type { AppTabContext } from "./context";
import { firstModelOffers, hasChatModel } from "./firstModels";

export function DashboardView({ ctx }: { ctx: AppTabContext }) {
  const { workspace, backendOnline, setError, refreshWorkspace, setActiveTab } = ctx;
  // "Start here" until a usable chat model is on disk (or one is loaded); the library scan must have finished.
  const anyChatModel = hasChatModel(ctx);
  const music = ctx.musicState.runtime;
  const musicRuns = !music || [music, music.sound, music.acemusic].some((lane) => lane && !lane.unavailableReason);
  return <DashboardTab
    system={workspace.system}
    recommendation={workspace.recommendation}
    runtime={workspace.runtime}
    activity={workspace.activity}
    backendOnline={backendOnline}
    hasChatModel={anyChatModel}
    onOpenModels={(area) => setActiveTab(modelsPageRequest(area))}
    firstModel={anyChatModel === false ? firstModelOffers(ctx) : null}
    musicRuns={musicRuns}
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
