/**
 * Top callout in VideoStudio — runtime status, chip row, and the
 * stack of contextual install actions (CUDA torch, LongLive, mlx-
 * video, mp4 encoder, missing tokenizer deps, GPU bundle bundle).
 *
 * Pulled out of ``VideoStudioTab.tsx`` so the tab keeps composition
 * + form rendering and the dense status/install UI lives in one
 * focused component.
 *
 * Extracted as part of the v0.8.0 Phase 2d-2a refactor.
 */

import { useTranslation } from "react-i18next";
import { CudaTorchLogPanel } from "../../components/CudaTorchLogPanel";
import { InstallLogPanel } from "../../components/InstallLogPanel";
import { TorchUpgradePill } from "../../components/TorchUpgradePill";
import { WanRuntimeInstaller } from "../../components/WanRuntimeInstaller";
import type {
  CudaTorchInstallResult,
  GpuBundleJobState,
  LongLiveJobState,
} from "../../api";
import type { VideoModelVariant, VideoRuntimeStatus } from "../../types";
import type { NativeBackendStatus } from "../../types/server";
import type { SystemStats } from "../../types/system";
import { MediaStudioBoosters } from "../../components/MediaStudioBoosters";


export interface VideoStudioRuntimeBannerProps {
  videoRuntimeStatus: VideoRuntimeStatus;
  loadedVideoVariant: VideoModelVariant | null;
  busy: boolean;
  busyAction: string | null;
  backendOnline: boolean;
  onRestartServer: () => void;
  onInstallCudaTorch?: () => void;
  installingCudaTorch?: boolean;
  cudaTorchResult?: CudaTorchInstallResult | null;
  // Computed flags (derived in the parent — passed in to avoid
  // duplicating logic).
  gpuBundleRestartRequired: boolean;
  isMlxVideoVariant: boolean;
  isAppleSiliconHost: boolean;
  isLongLiveVariant: boolean;
  isWanRepo: boolean;
  selectedRepo: string;
  mp4EncoderMissing: boolean;
  mlxVideoMissing: boolean;
  mlxVideoInstalledScaffold: boolean;
  missingTokenizerDeps: string[];
  otherMissingDependencies: string[];
  // LongLive
  longLiveStatus: VideoRuntimeStatus | null;
  longLiveJob: LongLiveJobState | null;
  installingLongLive: boolean;
  onInstallLongLive: () => void;
  // mlx-video
  mlxVideoStatus: VideoRuntimeStatus | null;
  installingMlxVideo: boolean;
  onInstallMlxVideo: () => void;
  // mp4 / tokenizer / GPU bundle install actions
  installingOutputDeps: boolean;
  installingGpuRuntime: boolean;
  gpuBundleJob: GpuBundleJobState | null;
  onInstallOutputDeps: () => void;
  onInstallTokenizerDeps: () => void;
  onInstallGpuRuntime: () => void;
  /** FU-056 Phase 4: capability snapshot + selected variant for the
   * "Performance boosters" sub-section. Both optional so older
   * backends + early-render states collapse cleanly. */
  selectedVideoVariant?: VideoModelVariant | null;
  nativeBackends?: NativeBackendStatus;
  /** Host description; the CUDA boosters hide on hosts without an NVIDIA GPU. */
  hostSystem?: Pick<SystemStats, "platform" | "arch" | "gpuVramTotalGb">;
  /**
   * Which part to render. "all" (default) is the whole banner. The Studio page splits it: "actions"
   * is only what needs the user before a clip can be made (an install, a restart), shown on the page
   * and empty when nothing is needed; "facts" is the message, the chips and the optional upgrades,
   * shown behind the status line's Details. The boosters are in neither: the page lists them under Expert.
   */
  section?: "all" | "facts" | "actions";
}


export function VideoStudioRuntimeBanner(props: VideoStudioRuntimeBannerProps) {
  const { t } = useTranslation("common");
  const {
    videoRuntimeStatus,
    loadedVideoVariant,
    busy,
    busyAction,
    backendOnline,
    onRestartServer,
    onInstallCudaTorch,
    installingCudaTorch,
    cudaTorchResult,
    gpuBundleRestartRequired,
    isMlxVideoVariant,
    isAppleSiliconHost,
    isLongLiveVariant,
    isWanRepo,
    selectedRepo,
    mp4EncoderMissing,
    mlxVideoMissing,
    mlxVideoInstalledScaffold,
    missingTokenizerDeps,
    otherMissingDependencies,
    longLiveStatus,
    longLiveJob,
    installingLongLive,
    onInstallLongLive,
    mlxVideoStatus,
    installingMlxVideo,
    onInstallMlxVideo,
    installingOutputDeps,
    installingGpuRuntime,
    gpuBundleJob,
    onInstallOutputDeps,
    onInstallTokenizerDeps,
    onInstallGpuRuntime,
    selectedVideoVariant,
    nativeBackends,
    hostSystem,
    section = "all",
  } = props;
  const facts = section !== "actions";
  const actions = section !== "facts";

  return (
    <div className={section === "all" ? "callout image-callout image-runtime-callout compact" : `video-runtime-banner video-runtime-banner--${section}`}>
      {/* torchInstallWarning is the loudest signal — when the installed
        * torch wheel doesn't match the host accelerator (e.g. +cpu wheel
        * on a CUDA box) generation silently runs on CPU at a fraction of
        * speed, while every other badge below would otherwise read green
        * ("Real engine ready" / "Device: cuda (expected)"). Render it as
        * the first visible element so users notice before queueing a
        * 5-minute "GPU" run that's actually CPU. */}
      {/* Mirror of the Image Studio callout: same three-state
        * single-banner pattern (post-install restart prompt /
        * GPU acceleration warning / nothing). Keeps the panel
        * uncluttered by never stacking two banners. */}
      {!actions ? null : cudaTorchResult?.ok && cudaTorchResult.requiresRestart ? (
        <div className="callout" style={{ marginBottom: "0.6rem" }}>
          <strong>{t("videoStudioRuntimeBanner.cudaTorchInstalledHeading", { defaultValue: "CUDA torch installed." })}</strong>{" "}
          {t("videoStudioRuntimeBanner.cudaTorchRestartIntro", {
            defaultValue: "The running backend still has the old torch in its module cache. Restart the backend to activate the new wheel",
          })}
          {cudaTorchResult.indexUrl
            ? ` (${cudaTorchResult.indexUrl.replace("https://download.pytorch.org/whl/", "")})`
            : ""}
          .
          <div style={{ marginTop: "0.5rem" }}>
            <button
              className="primary-button"
              type="button"
              onClick={() => onRestartServer()}
              disabled={busy}
            >
              {busyAction === "Restarting server..."
                ? t("videoStudioRuntimeBanner.restartingButton", { defaultValue: "Restarting..." })
                : t("videoStudioRuntimeBanner.restartBackendButton", { defaultValue: "Restart Backend" })}
            </button>
          </div>
          <CudaTorchLogPanel result={cudaTorchResult ?? null} />
        </div>
      ) : videoRuntimeStatus.torchInstallWarning ? (
        <div className="callout error" style={{ marginBottom: "0.6rem" }}>
          <strong>{t("videoStudioRuntimeBanner.gpuNotActiveHeading", { defaultValue: "GPU acceleration not active." })}</strong>{" "}
          {videoRuntimeStatus.torchInstallWarning}
          {onInstallCudaTorch
            && videoRuntimeStatus.torchInstallWarning.includes("Install CUDA torch") ? (
            <div style={{ marginTop: "0.5rem" }}>
              <button
                className="primary-button"
                type="button"
                onClick={() => onInstallCudaTorch()}
                disabled={Boolean(installingCudaTorch) || !backendOnline}
              >
                {installingCudaTorch
                  ? t("videoStudioRuntimeBanner.installingCudaTorch", { defaultValue: "Installing CUDA torch..." })
                  : t("videoStudioRuntimeBanner.installCudaTorch", { defaultValue: "Install CUDA torch" })}
              </button>
              <CudaTorchLogPanel result={cudaTorchResult ?? null} />
            </div>
          ) : null}
        </div>
      ) : null}
      {facts ? <p>{videoRuntimeStatus.message}</p> : null}
      {facts ? <div className="chip-row">
        <span className={`badge ${videoRuntimeStatus.realGenerationAvailable ? "success" : "warning"}`}>
          {videoRuntimeStatus.realGenerationAvailable
            ? t("videoStudioRuntimeBanner.realEngineReady", { defaultValue: "Real engine ready" })
            : t("videoStudioRuntimeBanner.fallbackActive", { defaultValue: "Fallback active" })}
        </span>
        {videoRuntimeStatus.torchInstallWarning ? (
          <span className="badge danger" title={videoRuntimeStatus.torchInstallWarning}>
            {t("videoStudioRuntimeBanner.cpuFallback", { defaultValue: "CPU fallback" })}
          </span>
        ) : null}
        {gpuBundleRestartRequired && !videoRuntimeStatus.realGenerationAvailable ? (
          <span className="badge warning">{t("videoStudioRuntimeBanner.restartRequired", { defaultValue: "Restart required" })}</span>
        ) : null}
        {/* The "Engine: …" muted chip is suppressed when a more
          * specific engine badge (mlx-video accent / LongLive
          * status) already renders below — they would otherwise
          * report the same activeEngine string twice. We still
          * surface it for diffusers/torch and for fallback states
          * since nothing else announces the engine in those cases. */}
        {isMlxVideoVariant
          && isAppleSiliconHost
          && mlxVideoStatus?.realGenerationAvailable ? null : (
          <span className="badge muted">{t("videoStudioRuntimeBanner.engineChip", {
            defaultValue: "Engine: {engine}",
            engine: videoRuntimeStatus.activeEngine,
          })}</span>
        )}
        {/* Prefer the actual-loaded device; fall back to the predicted
          * expectedDevice computed via nvidia-smi + find_spec (no torch
          * import). With nothing loaded yet, this reads "Device: cuda
          * (expected)" so users can confirm GPU will be used before
          * generate. Mirrors the image studio chip. */}
        {(() => {
          const resolved =
            videoRuntimeStatus.device
            ?? (videoRuntimeStatus.expectedDevice
              ? t("videoStudioRuntimeBanner.deviceExpectedSuffix", {
                  defaultValue: "{device} (expected)",
                  device: videoRuntimeStatus.expectedDevice,
                })
              : null);
          return resolved ? (
            <span className="badge muted">{t("videoStudioRuntimeBanner.deviceChip", {
              defaultValue: "Device: {device}",
              device: resolved,
            })}</span>
          ) : null;
        })()}
        {loadedVideoVariant ? (
          <span className="badge accent">{t("videoStudioRuntimeBanner.loadedChip", {
            defaultValue: "Loaded: {name}",
            name: loadedVideoVariant.name,
          })}</span>
        ) : null}
        {mp4EncoderMissing ? (
          <span className="badge warning">{t("videoStudioRuntimeBanner.mp4EncoderMissing", { defaultValue: "mp4 encoder missing" })}</span>
        ) : null}
        {missingTokenizerDeps.map((dependency) => (
          <span key={dependency} className="badge warning">{t("videoStudioRuntimeBanner.depMissing", {
            defaultValue: "{dependency} missing",
            dependency,
          })}</span>
        ))}
        {otherMissingDependencies.slice(0, 4).map((dependency) => (
          <span key={dependency} className="badge subtle">{dependency}</span>
        ))}
        {isLongLiveVariant && longLiveStatus ? (
          <span
            className={`badge ${
              longLiveStatus.realGenerationAvailable ? "success" : "warning"
            }`}
          >
            {longLiveStatus.realGenerationAvailable
              ? t("videoStudioRuntimeBanner.longLiveReady", { defaultValue: "LongLive ready" })
              : t("videoStudioRuntimeBanner.longLiveNotInstalled", { defaultValue: "LongLive not installed" })}
          </span>
        ) : null}
        {/* mlx-video chip — Apple Silicon only. Four states:
          * missing (warning), scaffold-installed (subtle), ready
          * (success), or active=true when an LTX-2 variant is
          * loaded and routing through mlx-video. Hidden off-platform. */}
        {mlxVideoMissing ? (
          <span className="badge warning">{t("videoStudioRuntimeBanner.mlxVideoNotInstalled", { defaultValue: "mlx-video not installed" })}</span>
        ) : null}
        {mlxVideoInstalledScaffold ? (
          <span className="badge subtle">{t("videoStudioRuntimeBanner.mlxVideoScaffold", { defaultValue: "mlx-video scaffold" })}</span>
        ) : null}
        {isAppleSiliconHost
          && mlxVideoStatus?.realGenerationAvailable
          && !isMlxVideoVariant ? (
          <span className="badge success">{t("videoStudioRuntimeBanner.mlxVideoReady", { defaultValue: "mlx-video ready" })}</span>
        ) : null}
        {isAppleSiliconHost
          && mlxVideoStatus?.realGenerationAvailable
          && isMlxVideoVariant ? (
          <span className="badge accent">{t("videoStudioRuntimeBanner.mlxVideoEngineChip", { defaultValue: "Engine: mlx-video" })}</span>
        ) : null}
      </div> : null}
      {/* Torch upgrade nudge — same self-contained pill as in Image
        * Studio. Only renders when real generation is working AND the
        * pip index serves a newer wheel than the one on disk. */}
      {facts && videoRuntimeStatus.realGenerationAvailable ? (
        <TorchUpgradePill
          backendOnline={backendOnline}
          onRestartBackend={onRestartServer}
          busy={busy}
        />
      ) : null}
      {/* FU-056 Phase 4: per-model accelerator install affordances.
        * Same shape as Image Studio's boosters section. Renders nothing
        * when the variant has no applicable accelerators (e.g. SD-class
        * UNet repos, non-DiT video) — the section folds away. */}
      {section === "all" && videoRuntimeStatus.realGenerationAvailable ? (
        <MediaStudioBoosters
          selectedVariant={selectedVideoVariant ?? null}
          nativeBackends={nativeBackends}
          hostSystem={hostSystem}
        />
      ) : null}
      {actions && isLongLiveVariant && longLiveStatus && !longLiveStatus.realGenerationAvailable ? (
        <div className="image-runtime-actions">
          <p className="muted-text">
            {longLiveStatus.message}{" "}
            {t("videoStudioRuntimeBanner.longLiveDescription", {
              defaultValue:
                "LongLive runs in an isolated venv at",
            })}
            {" "}<code>~/.chaosengine/longlive</code>{" "}
            {t("videoStudioRuntimeBanner.longLiveDescriptionTail", {
              defaultValue:
                "so its CUDA-specific deps don't clash with the main runtime. Install can take 10–20 minutes — pip deps, optional flash-attn build, then ~8 GB of HF weights.",
            })}
          </p>
          <button
            className="primary-button"
            type="button"
            onClick={() => onInstallLongLive()}
            disabled={installingLongLive || !backendOnline}
          >
            {installingLongLive
              ? t("videoStudioRuntimeBanner.installingLongLive", { defaultValue: "Installing LongLive..." })
              : t("videoStudioRuntimeBanner.installLongLive", { defaultValue: "Install LongLive" })}
          </button>
          <InstallLogPanel job={longLiveJob} variant="longlive" />
        </div>
      ) : null}
      {/* mlx-video install — Apple Silicon only, surfaces when the
        * probe reports the package missing. Once installed the chip
        * flips to the scaffold state and the button hides; the
        * generate path itself lands with FU-009. */}
      {actions && mlxVideoMissing ? (
        <div className="image-runtime-actions">
          <p className="muted-text">
            {mlxVideoStatus?.message ?? t("videoStudioRuntimeBanner.mlxVideoMissingFallback", { defaultValue: "mlx-video not installed." })}{" "}
            {t("videoStudioRuntimeBanner.mlxVideoDescription", {
              defaultValue:
                "Adds native MLX video generation for Wan2.1 / Wan2.2 / LTX-2 on Apple Silicon — faster than diffusers+MPS once the generation path lands.",
            })}
          </p>
          <button
            className="primary-button"
            type="button"
            onClick={() => onInstallMlxVideo()}
            disabled={installingMlxVideo || !backendOnline}
          >
            {installingMlxVideo
              ? t("videoStudioRuntimeBanner.installingMlxVideo", { defaultValue: "Installing mlx-video..." })
              : t("videoStudioRuntimeBanner.installMlxVideo", { defaultValue: "Install mlx-video" })}
          </button>
        </div>
      ) : null}
      {/* FU-025 part 9 (restored UX): surface the Wan MLX runtime
        * convert action when the user picks a Wan-AI variant on
        * Apple Silicon. Shows a "Ready" chip if the converted MLX
        * dir is already on disk, an "Install" button otherwise.
        * Self-contained component — owns its own polling. */}
      {facts && isWanRepo && isAppleSiliconHost && !mlxVideoMissing ? (
        <WanRuntimeInstaller repo={selectedRepo} />
      ) : null}
      {/* The GPU runtime install brings these packages too: no second pip run into the same folder while it
        * runs, or before the restart that loads what it installed, and no separate offer before it is installed. */}
      {actions && mp4EncoderMissing && videoRuntimeStatus.realGenerationAvailable && !installingGpuRuntime && !gpuBundleRestartRequired ? (
        <div className="image-runtime-actions">
          <p className="muted-text">
            {t("videoStudioRuntimeBanner.mp4EncoderPrompt", {
              defaultValue:
                "Video generation needs imageio + imageio-ffmpeg to write mp4 files. Install them into the backend environment now?",
            })}
          </p>
          <button
            className="primary-button"
            type="button"
            onClick={() => onInstallOutputDeps()}
            disabled={installingOutputDeps || !backendOnline}
          >
            {installingOutputDeps
              ? t("videoStudioRuntimeBanner.installing", { defaultValue: "Installing..." })
              : t("videoStudioRuntimeBanner.installMp4Encoder", { defaultValue: "Install mp4 encoder" })}
          </button>
        </div>
      ) : null}
      {actions && missingTokenizerDeps.length > 0 && videoRuntimeStatus.realGenerationAvailable && !installingGpuRuntime && !gpuBundleRestartRequired ? (
        <div className="image-runtime-actions">
          <p className="muted-text">
            {t("videoStudioRuntimeBanner.tokenizerDepsIntro", {
              defaultValue:
                "Some video models load tokenizer / text-encoder packages on demand. The following are missing and would block generation:",
            })}{" "}
            <strong>{missingTokenizerDeps.join(", ")}</strong>.{" "}
            {t("videoStudioRuntimeBanner.tokenizerDepsOutro", {
              defaultValue: "Install them now to avoid a mid-generate error.",
            })}
          </p>
          <button
            className="primary-button"
            type="button"
            onClick={() => onInstallTokenizerDeps()}
            disabled={installingOutputDeps || !backendOnline}
          >
            {installingOutputDeps
              ? t("videoStudioRuntimeBanner.installing", { defaultValue: "Installing..." })
              : t("videoStudioRuntimeBanner.installTokenizers", {
                  defaultValue: "Install tokenizers ({count})",
                  count: missingTokenizerDeps.length,
                })}
          </button>
        </div>
      ) : null}
      {!actions ? null : gpuBundleRestartRequired && gpuBundleJob ? (
        <>
          <div className="image-runtime-actions">
            <p className="muted-text">
              {t("videoStudioRuntimeBanner.gpuRuntimeInstalledIntro", {
                defaultValue: "GPU runtime installed to",
              })}{" "}
              <code>{gpuBundleJob.targetDir ?? t("videoStudioRuntimeBanner.extrasFallback", { defaultValue: "extras" })}</code>.{" "}
              {t("videoStudioRuntimeBanner.gpuRuntimeInstalledOutro", {
                defaultValue:
                  "The running backend still has its old import cache — click Restart Backend to activate the new runtime, then video generation will use it.",
              })}
            </p>
            <div className="button-row">
              <button
                className="primary-button"
                type="button"
                onClick={() => onRestartServer()}
                disabled={busy}
              >
                {busyAction === "Restarting server..."
                  ? t("videoStudioRuntimeBanner.restartingButton", { defaultValue: "Restarting..." })
                  : t("videoStudioRuntimeBanner.restartBackendToActivate", { defaultValue: "Restart Backend to activate" })}
              </button>
            </div>
          </div>
          <InstallLogPanel job={gpuBundleJob} />
        </>
      ) : !videoRuntimeStatus.realGenerationAvailable ? (
        <>
          <div className="image-runtime-actions">
            <p className="muted-text">
              {t("videoStudioRuntimeBanner.gpuRuntimeInstallPrompt", {
                defaultValue:
                  "Video generation needs the GPU runtime bundle (torch + diffusers + tokenizers, ~2.5 GB). Install it once — it writes to a persistent user-local directory so subsequent app updates don't re-download it.",
              })}
            </p>
            <div className="button-row">
              <button
                className="primary-button"
                type="button"
                onClick={() => onInstallGpuRuntime()}
                disabled={installingGpuRuntime || !backendOnline}
              >
                {installingGpuRuntime
                  ? t("videoStudioRuntimeBanner.installingGpuRuntime", { defaultValue: "Installing GPU runtime..." })
                  : t("videoStudioRuntimeBanner.installGpuRuntime", { defaultValue: "Install GPU runtime" })}
              </button>
              <button className="secondary-button" type="button" onClick={() => onRestartServer()} disabled={busy}>
                {busyAction === "Restarting server..."
                  ? t("videoStudioRuntimeBanner.restartingButton", { defaultValue: "Restarting..." })
                  : t("videoStudioRuntimeBanner.restartBackendButton", { defaultValue: "Restart Backend" })}
              </button>
            </div>
          </div>
          <InstallLogPanel job={gpuBundleJob} />
        </>
      ) : null}
    </div>
  );
}
