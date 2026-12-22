import { setFilmReturn } from "../features/storyboard/filmReturn";
import { useMemo } from "react";
import { useTranslation } from "react-i18next";
import { adviceOptionLabel, recommendedFirst } from "../components/studio/adviceText";
import { modelsPageRequest } from "../constants/tabRedirects";
import { FilmAdviceContext, type AdvisedModel, type FilmAdvice } from "../features/storyboard/FilmModelAdvice";
import type { AdviceJob } from "../types";
import type { ChatModelOption } from "../types/chat";
import type { VideoFitSource } from "../features/storyboard/formatLogic";
import { ProjectListTab } from "../features/storyboard/ProjectListTab";
import { ProjectShell, type ProjectWorkspaceDeps } from "../features/storyboard/ProjectShell";
import { projectName, useProjectRoute } from "../features/storyboard/projectRoute";
import type { AppTabContext } from "./context";

/**
 * The Projects entry (D-65): the project list, or one project in its shell. Which one shows comes from the
 * stored route, so the entry reopens where the user left off; galleries and old tab ids write the route
 * before they move here. Only reachable when HOME_STUDIO_ENABLED is true.
 */
export function videoFitSource(ctx: AppTabContext): VideoFitSource {
  const status = ctx.videoState.videoRuntimeStatus;
  return {
    variants: ctx.videoState.installedVideoVariants,
    // Before a model loads ``device`` is null: the backend's expected device beats a guess from the browser (B1537).
    device: status.device ?? status.expectedDevice ?? null,
    deviceMemoryGb: status.deviceMemoryGb ?? null,
    residentGb: ctx.workspace.runtime.residentModelGb ?? null,
  };
}

type TFn = (key: string, options: Record<string, unknown>) => string;

/** A film's picker choices: the recommended model first and marked, the rest in their order. */
const choices = (t: TFn, variants: AdvisedModel[], jobs: AdviceJob[]) =>
  recommendedFirst(variants, jobs).map((variant) => ({ id: variant.id, name: adviceOptionLabel(t, variant.name, variant, jobs) }));

/** The Plan tab's chat model (S8): the installed chat models it can load in place, and what is loaded now. */
function planChat(ctx: AppTabContext) {
  const options: ChatModelOption[] = ctx.libraryChatOptions;
  return {
    chatModels: options.map((option) => ({ key: option.key, label: option.label, detail: option.detail, repo: option.canonicalRepo ?? option.modelRef })),
    preferredChatModel: ctx.activeThreadOption?.key ?? null,
    loadedChatModel: ctx.workspace.runtime.loadedModel?.name ?? null,
    loadedSupportsTools: ctx.workspace.runtime.loadedModel?.capabilities?.supportsTools ?? null,
    loadedContextTokens: ctx.workspace.runtime.loadedModel?.contextTokens ?? null,
    onLoadChatModel: async (key: string) => {
      const option = options.find((item) => item.key === key);
      if (!option) return;
      await ctx.handleLoadModel({
        modelRef: option.modelRef,
        modelName: option.model,
        canonicalRepo: option.canonicalRepo,
        source: option.source,
        backend: option.backend,
        path: option.path ?? undefined,
      });
    },
  };
}

export function StoryboardView({ ctx }: { ctx: AppTabContext }) {
  const [route, go] = useProjectRoute();
  const imageVariants = ctx.imgState.installedImageVariants;
  const videoVariants = ctx.videoState.installedVideoVariants;
  const { t } = useTranslation("studio");
  const tf = t as unknown as TFn;
  // A film's stills are marked for keeping a character's look, its clips for starting from a picture.
  const imageModels = useMemo(() => choices(tf, imageVariants, ["pictures-look"]), [tf, imageVariants]);
  const videoModels = useMemo(() => choices(tf, videoVariants, ["clip-from-picture"]), [tf, videoVariants]);
  const allImages = ctx.imgState.imageCatalog;
  const allVideos = ctx.videoState.videoCatalog;
  const filmAdvice: FilmAdvice = useMemo(
    () => ({
      image: allImages.flatMap((family) => family.variants),
      video: allVideos.flatMap((family) => family.variants),
      onGet: (kind) => void ctx.setActiveTab(modelsPageRequest(kind, "available")),
    }),
    [allImages, allVideos, ctx],
  );
  const videoFit = videoFitSource(ctx);

  if (!route.projectId) {
    return (
      <FilmAdviceContext.Provider value={filmAdvice}>
        <ProjectListTab
          backendOnline={ctx.backendOnline}
          videoFit={videoFit}
          imageModels={imageModels}
          videoModels={videoModels}
          chatModels={planChat(ctx).chatModels}
          chatModelInstalled={ctx.libraryChatOptions.length > 0}
          onOpenProject={(id, created, tab) => go(id, created ? (tab ?? "overview") : undefined)}
        />
      </FilmAdviceContext.Provider>
    );
  }

  const deps: ProjectWorkspaceDeps = {
    imageGallery: ctx.imgState.imageOutputs,
    videoGallery: ctx.videoState.videoOutputs,
    refreshGalleries: () => {
      void ctx.imgState.refreshImageOutputs();
      void ctx.videoState.refreshVideoOutputs();
    },
    imageModels,
    videoModels,
    videoFit,
    dataDirectory: ctx.settings.settingsDraft.dataDirectory,
    chat: planChat(ctx),
    onOpenAppTab: (tab, search) => {
      // The page says "Back to {film}" while it is the one the film opened; Chat Models opens on the model asked for,
      // Music Models puts the film's music pick first.
      const film = projectName(route.projectId);
      setFilmReturn(film ? { tab, film, ...(tab === "music-models" && search ? { pick: search } : {}) } : null);
      if (tab === "chat-models" && search) ctx.models.setSearchInput(search);
      // A Studio opens on the film's model, to install the engine it waits for.
      if (tab === "image-studio") return ctx.imgState.openImageStudio(search);
      if (tab === "video-studio") return ctx.videoState.openVideoStudio(search);
      void ctx.setActiveTab(tab);
    },
  };
  return (
    <FilmAdviceContext.Provider value={filmAdvice}>
      <ProjectShell
        key={route.projectId}
        projectId={route.projectId}
        tab={route.tab}
        resume={route.resume === true}
        backendOnline={ctx.backendOnline}
        deps={deps}
        onBack={() => go(null)}
        onTab={(tab) => go(route.projectId, tab)}
      />
    </FilmAdviceContext.Provider>
  );
}
