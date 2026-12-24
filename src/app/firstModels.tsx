/** The first chat model for this computer, as Start here, Chat and Chat Models offer it (SHELL-16, FS-04, FS-07). */
import type { ReactNode } from "react";
import { modelsPageRequest } from "../constants";
import { firstRunPick, quickTryPick, type FirstRunPick } from "../features/dashboard/chatPick";
import { FirstModelOffer } from "../features/dashboard/FirstModelOffer";
import { askForModelRow } from "../features/models/openRow";
import type { AppTabContext } from "./context";

/** A usable chat model is on disk, or one is loaded. Undefined until the library scan has finished. */
export function hasChatModel({ workspace, chatLibrary }: AppTabContext): boolean | undefined {
  if (workspace.libraryStatus === "scanning") return undefined;
  return Boolean(workspace.runtime.loadedModel) || chatLibrary.some((item) => !item.broken && !item.path.startsWith("download://"));
}

export function firstModelFor({ workspace }: AppTabContext): FirstRunPick | null {
  return firstRunPick(workspace.featuredModels ?? [], workspace.recommendation?.bestFit);
}

/** Chat Models with this row in view, whatever was searched for or filtered there before. */
function openRow({ models, setAreaAvailability, setActiveTab }: AppTabContext, id: string): void {
  models.setSearchInput("");
  models.setDiscoverCapFilter(null);
  models.setDiscoverFormatFilter(null);
  models.setDiscoverAccelFilter(null);
  models.setChatModelsBackendFilter(null);
  setAreaAvailability("chat", "all");
  askForModelRow(id);
  setActiveTab(modelsPageRequest("chat"));
}

/** The buttons that get it, and with ``quickTry`` a small model beside it. Null when no chat model can be named. */
export function firstModelOffers(ctx: AppTabContext, { quickTry = false }: { quickTry?: boolean } = {}): ReactNode {
  const { activeDownloads, handleDownloadModel } = ctx.models;
  const first = firstModelFor(ctx);
  const small = quickTry ? quickTryPick(ctx.workspace.featuredModels ?? []) : null;
  const offer = (pick: FirstRunPick, isSmall: boolean) => (
    <FirstModelOffer
      key={pick.id}
      pick={pick}
      quickTry={isSmall}
      download={activeDownloads[pick.repo]}
      primary={!isSmall || !first}
      testId={isSmall ? "quick-try-model" : "first-model"}
      onGet={() => {
        void handleDownloadModel(pick.repo);
        openRow(ctx, pick.id);
      }}
      onOpen={() => openRow(ctx, pick.id)}
      onRetry={() => void handleDownloadModel(pick.repo)}
    />
  );
  if (!first && !small) return null;
  return (
    <>
      {first ? offer(first, false) : null}
      {small && small.repo !== first?.repo ? offer(small, true) : null}
    </>
  );
}
