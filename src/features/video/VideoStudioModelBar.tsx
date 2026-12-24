/**
 * The top of the Video Studio form: the model picker and one status line (D0173). The engine's
 * message, its chips and the model's facts sit behind the line's Details; anything that needs the
 * user before a clip can be made (an engine to install, a restart) shows on the page under it.
 */
import { useTranslation } from "react-i18next";
import { EngineMissingNotice } from "../../components/EngineMissingNotice";
import { Ltx2EngineBanner } from "../../components/Ltx2EngineBanner";
import { ModelAdviceLine } from "../../components/studio/ModelAdvice";
import { DownloadFailure, termsPage } from "../../components/studio/DownloadFailure";
import { EmptyPickNote } from "../../components/studio/EmptyPickNote";
import { FirstModelCard } from "../../components/studio/FirstModelCard";
import { ModelsUnread } from "../../components/studio/ModelsUnread";
import { adviceOptionLabel, recommendedFamiliesFirst, recommendedFor } from "../../components/studio/adviceText";
import { engineBlockedText, engineStatusText } from "../../components/studio/engineText";
import { StudioStatusLine, type StudioModelState } from "../../components/studio/StudioStatusLine";
import { useSdcppCheck } from "../../hooks/useSdcppInstall";
import type { DownloadStatus } from "../../api";
import type { AdviceJob, VideoModelVariant } from "../../types";
import { modelsPageRequest } from "../../constants/tabRedirects";
import { downloadProgressLabel, mediaDownloadGb, number, videoDownloadRepos, videoDownloadStatusForVariant, videoPrimarySizeLabel, videoSecondarySizeLabel } from "../../utils";
import { pickVideoDownloadStatus } from "./downloadActions";
import { isGpuBundleActive } from "./installActions";
import type { VideoStudioModel } from "./useVideoStudioModel";
import { VideoStudioRuntimeBanner } from "./VideoStudioRuntimeBanner";
import type { VideoStudioTabProps } from "./videoStudioProps";
import { VIDEO_RUNTIME_UNKNOWN, videoEngineProblem } from "./videoStudioStatus";

/**
 * " — {family}" after a variant's name, left out when the name already starts with the family's name
 * ("LTX-2.3 · distilled 4-bit (diffusers)" in "LTX-2.3 (diffusers)"), so the option does not say it twice.
 */
export function familySuffix(variantName: string, familyName: string): string {
  const base = familyName.replace(/\s*\([^)]*\)\s*$/, "").trim().toLowerCase();
  return base && variantName.trim().toLowerCase().startsWith(base) ? "" : ` — ${familyName}`;
}

interface SectionProps {
  p: VideoStudioTabProps;
  m: VideoStudioModel;
}

/** The row's last download. By its repos too: a page loaded again no longer knows which row a download was started for. */
function lastDownload(downloads: Record<string, DownloadStatus>, row: VideoModelVariant): DownloadStatus | undefined {
  return videoDownloadStatusForVariant(downloads, row)
    ?? pickVideoDownloadStatus(videoDownloadRepos(row).map((repo) => downloads[repo]).filter(Boolean));
}

/** The model takes more than all the memory of this computer: no engine is offered for it, the memory warning says why. */
const tooLarge = (p: VideoStudioTabProps): boolean => Boolean(p.selectedVideoVariant?.fit?.overTotal);

function RuntimeBanner({ p, m, section }: SectionProps & { section: "facts" | "actions" }) {
  return (
    <VideoStudioRuntimeBanner
      section={section}
      hostSystem={p.hostSystem}
      videoRuntimeStatus={m.selectedVideoRuntimeStatus}
      loadedVideoVariant={p.loadedVideoVariant}
      busy={p.busy}
      busyAction={p.busyAction}
      backendOnline={p.backendOnline}
      onRestartServer={p.onRestartServer}
      onInstallCudaTorch={p.onInstallCudaTorch}
      installingCudaTorch={p.installingCudaTorch}
      cudaTorchResult={p.cudaTorchResult}
      gpuBundleRestartRequired={m.gpuBundleRestartRequired}
      isMlxVideoVariant={m.isMlxVideoVariant}
      isAppleSiliconHost={m.isAppleSiliconHost}
      mp4EncoderMissing={m.mp4EncoderMissing}
      mlxVideoMissing={m.mlxVideoMissing && !(section === "actions" && tooLarge(p))}
      mlxVideoInstalledScaffold={m.mlxVideoInstalledScaffold}
      missingTokenizerDeps={p.selectedVideoVariant?.engine === "sdcpp" ? [] : m.missingTokenizerDeps}
      otherMissingDependencies={m.otherMissingDependencies}
      mlxVideoStatus={p.mlxVideoStatus}
      installingMlxVideo={p.installingMlxVideo}
      onInstallMlxVideo={() => void p.onInstallMlxVideo()}
      installingOutputDeps={m.installingOutputDeps}
      installingGpuRuntime={m.installingGpuRuntime || isGpuBundleActive(p.gpuBundleJob)}
      gpuBundleJob={p.gpuBundleJob}
      onInstallOutputDeps={() => void m.handleInstallOutputDeps()}
      onInstallTokenizerDeps={() => void m.handleInstallTokenizerDeps()}
      onInstallGpuRuntime={() => void m.handleInstallGpuRuntime()}
      selectedVideoVariant={p.selectedVideoVariant}
      nativeBackends={p.nativeBackends}
    />
  );
}

/** Installs and restarts the chosen model needs before it can make a clip. Renders nothing when there are none. */
export function VideoStudioAttention({ p, m, onLtx2MissingChange }: SectionProps & { onLtx2MissingChange?: (missing: boolean) => void }) {
  return (
    <>
      <Ltx2EngineBanner modelNeedsLtx2={m.ltx2MlxEngine && !tooLarge(p)} install={p.ltx2Install} onMissingChange={onLtx2MissingChange} />
      <EngineMissingNotice key={p.selectedVideoVariant?.id} gap={tooLarge(p) ? null : p.selectedVideoVariant?.engineMissing} />
      <RuntimeBanner p={p} m={m} section="actions" />
    </>
  );
}

export function VideoStudioModelBar({
  p,
  m,
  largestSize,
  ltx2Missing = false,
}: SectionProps & { largestSize: { width: number; height: number } | null; ltx2Missing?: boolean }) {
  const { t } = useTranslation("studio");
  const variant = p.selectedVideoVariant;
  // The line never says ready, or "loads on first run", while the engine the row runs on is missing.
  const problem = videoEngineProblem({
    ltx2Missing: m.ltx2MlxEngine && ltx2Missing,
    restartRequired: m.gpuBundleRestartRequired,
    engineAvailable: m.selectedVideoRuntimeStatus.realGenerationAvailable,
    engineUnknown: m.selectedVideoRuntimeStatus.activeEngine === VIDEO_RUNTIME_UNKNOWN,
    mlxVideoMissing: m.isMlxVideoVariant && m.mlxVideoMissing,
    gpuInactive: Boolean(m.selectedVideoRuntimeStatus.torchInstallWarning),
  });
  const problemLabel: Record<NonNullable<typeof problem>, string> = {
    ltx2: t("videoStudio.status.ltx2Missing", { defaultValue: "LTX-2.3 engine not installed" }),
    restart: t("videoStudio.status.restartNeeded", { defaultValue: "Restart the backend to finish the install" }),
    unknown: t("runtimeBanner.runtimeUnavailable", { defaultValue: "Runtime unavailable" }),
    runtime: t("videoStudio.status.engineNotReady", { defaultValue: "Video engine not installed" }),
    mlxVideo: t("videoStudio.status.mlxVideoMissing", { defaultValue: "mlx-video engine not installed" }),
    gpuInactive: t("videoStudio.status.gpuInactive", { defaultValue: "GPU acceleration not active" }),
  };
  const engineGap = variant?.engineMissing ?? null;
  const engineCheck = useSdcppCheck(engineGap, variant?.id);
  const downloadBlocked = engineBlockedText(engineGap);
  const state: StudioModelState = !m.isDownloaded || problem || engineGap ? "notInstalled" : p.selectedVideoLoaded ? "ready" : "loadsOnFirstRun";
  const label = m.isDownloading
    ? downloadProgressLabel(m.downloadState)
    : !m.isDownloaded
      ? variant?.hasLocalData
        ? t("videoStudio.badges.incomplete", { defaultValue: "Incomplete" })
        : undefined
      : problem
        ? problemLabel[problem]
        : engineGap
          ? engineStatusText(engineGap, engineCheck)
          : undefined;
  // The clip carries sound: the LTX-2 engines do, and the catalogue tags the rows that do.
  const makesSound = Boolean(variant && (m.ltx2MlxEngine || variant.styleTags?.includes("audio")));
  // The advice is for the job in hand: a clip from the start picture once one is added, else a clip from words.
  const jobs: AdviceJob[] = [p.videoStartImage ? "clip-from-picture" : "clip-from-words"];
  const tf = t as unknown as (key: string, options: Record<string, unknown>) => string;
  const rows = p.videoCatalog.flatMap((family) => family.variants);
  const last = variant ? lastDownload(p.activeVideoDownloads, variant) : undefined;

  if (!m.hasAnyInstalled && !p.catalogLoading) {
    return (
      <div className="video-studio__model">
        {p.videoCatalog.length === 0 ? (
          // The list did not come: what is installed is unknown, so do not say that nothing is.
          <ModelsUnread kind="video" onRetry={p.onReloadModels} />
        ) : (
          <FirstModelCard
            kind="video"
            rows={rows}
            jobs={["clip-from-words", "clip-from-picture"]}
            selected={variant}
            engineLater={(row) => row.engine !== "sdcpp" && !row.engineMissing && !row.runtime?.toLowerCase().includes("ltx-2-mlx") && !p.videoRuntimeStatus.realGenerationAvailable}
            download={(row) => lastDownload(p.activeVideoDownloads, row)}
            disabled={!p.backendOnline}
            onDownload={(row) => {
              p.onSelectedVideoModelIdChange(row.id);
              p.onVideoDownload(row.repo, row.id);
            }}
            onOpenModels={() => p.onActiveTabChange(modelsPageRequest("video", "available"))}
            onOpenExternalUrl={p.onOpenExternalUrl}
            onOpenSettings={() => p.onActiveTabChange("settings")}
          />
        )}
      </div>
    );
  }

  return (
    <div className="video-studio__model">
      <label className="video-studio__picker">
        {t("video.modelLabel", { defaultValue: "Model" })}
        {m.hasAnyInstalled ? (
          <select className="text-input" value={p.selectedVideoModelId} onChange={(event) => p.onSelectedVideoModelIdChange(event.target.value)}>
            {recommendedFamiliesFirst(m.studioFamilies, jobs).flatMap((family) =>
              family.variants.map((option) => {
                const downloadState = videoDownloadStatusForVariant(p.activeVideoDownloads, option);
                const suffix = option.availableLocally
                  ? ` (${t("videoStudio.modelOption.installed", { defaultValue: "installed" })})`
                  : downloadState?.state === "downloading"
                    ? ` (${downloadProgressLabel(downloadState)})`
                    : ` (${t("videoStudio.modelOption.incomplete", { defaultValue: "incomplete" })})`;
                return (
                  <option key={option.id} value={option.id}>
                    {adviceOptionLabel(tf, option.name, option, jobs)}
                    {familySuffix(option.name, family.name)}
                    {suffix}
                  </option>
                );
              }),
            )}
          </select>
        ) : p.catalogLoading ? (
          <p className="muted-text">{t("videoStudio.noModelsCallout.loading", { defaultValue: "Loading the video models…" })}</p>
        ) : null}
      </label>
      <EmptyPickNote kind="video" rows={rows} jobs={["clip-from-words", "clip-from-picture"]} said={engineGap}
        onOpenModels={() => p.onActiveTabChange(modelsPageRequest("video", "available"))} />

      {variant && m.hasAnyInstalled ? (
        <StudioStatusLine
          state={state}
          label={label}
          sizeGb={(m.isDownloaded ? variant.onDiskGb : null) ?? mediaDownloadGb(variant)}
          facts={[
            makesSound && t("videoStudio.status.makesSound", { defaultValue: "makes sound" }),
            largestSize
              && t("videoStudio.status.upTo", {
                defaultValue: "up to {width} × {height} on this computer",
                width: largestSize.width,
                height: largestSize.height,
              }),
          ]}
          action={
            !m.isDownloaded && !m.isDownloading ? (
              <button
                className="secondary-button small-button"
                type="button"
                disabled={!p.backendOnline || Boolean(downloadBlocked)}
                title={downloadBlocked ?? undefined}
                onClick={() => p.onVideoDownload(variant.repo, variant.id)}
              >
                {t("videoStudio.actions.downloadModel", { defaultValue: "Download model" })}
              </button>
            ) : undefined
          }
          details={
            <div className="video-studio__details">
              <RuntimeBanner p={p} m={m} section="facts" />
              <div className="image-library-stats">
                <span>{videoPrimarySizeLabel(variant)}</span>
                {videoSecondarySizeLabel(variant) ? <span>{videoSecondarySizeLabel(variant)}</span> : null}
                <span>{variant.recommendedResolution}</span>
                <span>{t("videoStudio.stats.clipDuration", { defaultValue: "{value}s clip", value: number(variant.defaultDurationSeconds) })}</span>
                <span className="badge subtle">{p.selectedVideoFamily?.name ?? variant.provider}</span>
                {m.isDownloaded ? (
                  <span className="badge success">{t("videoStudio.badges.installed", { defaultValue: "Installed" })}</span>
                ) : m.isDownloading ? (
                  <span className="badge accent">{downloadProgressLabel(m.downloadState)}</span>
                ) : (
                  <span className="badge warning" title={variant.localStatusReason ?? undefined}>
                    {variant.hasLocalData
                      ? t("videoStudio.badges.incomplete", { defaultValue: "Incomplete" })
                      : t("videoStudio.badges.notDownloaded", { defaultValue: "Not downloaded" })}
                  </span>
                )}
                {p.selectedVideoLoaded ? <span className="badge accent">{t("videoStudio.badges.inMemory", { defaultValue: "In memory" })}</span> : null}
                {p.videoRuntimeLoadedDifferentModel && p.loadedVideoVariant ? (
                  <span className="badge muted">
                    {t("videoStudio.badges.loadedModel", { defaultValue: "Loaded model: {name}", name: p.loadedVideoVariant.name })}
                  </span>
                ) : null}
              </div>
            </div>
          }
        />
      ) : null}

      {/* After the status line, one quiet line that opens the better options, as in Image Studio (M13). */}
      {variant && m.hasAnyInstalled ? (
        <ModelAdviceLine
          pictureInput={variant.pictureInput}
          row={variant}
          jobs={jobs}
          suggest={recommendedFor(rows, jobs[0])}
          onGet={() => p.onActiveTabChange(modelsPageRequest("video", "available"))}
          forPictures={recommendedFor(rows, "clip-from-picture")}
          onSwitch={p.onSelectedVideoModelIdChange}
          quiet
        />
      ) : null}

      {variant && !m.isDownloaded && last?.state === "failed" && last.error ? (
        <div className="callout image-callout" role="alert">
          <strong>{t("common:actionErrors.download", { defaultValue: "Download failed" })}</strong>
          <DownloadFailure
            name={variant.name} error={last.error} terms={termsPage(variant)} link={variant.link}
            onOpenExternalUrl={p.onOpenExternalUrl} onOpenSettings={() => p.onActiveTabChange("settings")}
          />
        </div>
      ) : null}
      {variant?.localStatusReason && !m.isDownloaded && !m.isDownloading ? (
        <p className="muted-text video-studio__warning">{variant.localStatusReason}</p>
      ) : null}
    </div>
  );
}
