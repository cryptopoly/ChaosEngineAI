/**
 * Top callout in ImageStudio — runtime status, chip row, model
 * preload/unload row, and the GPU runtime install action stack.
 *
 * Pulled out of ``ImageStudioTab.tsx`` as part of the v0.8.0
 * Phase 2d-2b refactor.
 */

import { useTranslation } from "react-i18next";
import { Disclosure } from "../../components/Disclosure";
import { CudaTorchLogPanel } from "../../components/CudaTorchLogPanel";
import { InstallLogPanel } from "../../components/InstallLogPanel";
import { TorchUpgradePill } from "../../components/TorchUpgradePill";
import type {
  CudaTorchInstallResult,
  GpuBundleJobState,
} from "../../api";
import type { ImageModelVariant, ImageRuntimeStatus } from "../../types";
import type { NativeBackendStatus } from "../../types/server";
import type { SystemStats } from "../../types/system";
import { MediaStudioBoosters } from "../../components/MediaStudioBoosters";


export interface ImageStudioRuntimeBannerProps {
  imageRuntimeStatus: ImageRuntimeStatus;
  selectedImageVariant: ImageModelVariant | null;
  selectedImageLoaded: boolean;
  selectedImageWillLoadOnGenerate: boolean;
  imageRuntimeLoadedDifferentModel: boolean;
  loadedImageVariant: ImageModelVariant | null;
  busy: boolean;
  busyAction: string | null;
  imageBusy: boolean;
  backendOnline: boolean;
  onRestartServer: () => void;
  onInstallCudaTorch?: () => void;
  installingCudaTorch?: boolean;
  cudaTorchResult?: CudaTorchInstallResult | null;
  installingImageRuntime: boolean;
  gpuBundleJob: GpuBundleJobState | null;
  onInstallImageRuntime: () => void;
  /** FU-056 Phase 3: capability snapshot for the "Performance
   * boosters" sub-section. Optional — collapses to the "available"
   * card state if the backend hasn't probed yet. */
  nativeBackends?: NativeBackendStatus;
  /** Host description; the CUDA boosters hide on hosts without an NVIDIA GPU. */
  hostSystem?: Pick<SystemStats, "platform" | "arch" | "gpuVramTotalGb">;
  /** The Studio shows the boosters under Expert instead (D0175). */
  hideBoosters?: boolean;
}


export function ImageStudioRuntimeBanner(props: ImageStudioRuntimeBannerProps) {
  const { t } = useTranslation("studio");
  const {
    imageRuntimeStatus,
    selectedImageVariant,
    selectedImageLoaded,
    selectedImageWillLoadOnGenerate,
    imageRuntimeLoadedDifferentModel,
    loadedImageVariant,
    busy,
    busyAction,
    imageBusy,
    backendOnline,
    onRestartServer,
    onInstallCudaTorch,
    installingCudaTorch,
    cudaTorchResult,
    installingImageRuntime,
    gpuBundleJob,
    onInstallImageRuntime,
    nativeBackends,
    hostSystem,
    hideBoosters,
  } = props;
  // The status could not be read, so whether the engine is there is not known: the reason and a restart, no install.
  const engineUnknown = imageRuntimeStatus.activeEngine === "unavailable" && !installingImageRuntime;

  return (
    <div className="callout image-callout image-runtime-callout">
      {/* torchInstallWarning is the loudest signal -- e.g. +cpu torch
        * wheel on a CUDA host -- so render it as a banner above the
        * chip row. Without this, "Real local generation available" +
        * "Device: cuda (expected)" would still light up green while
        * the user's NVIDIA GPU sits idle and generation runs on CPU
        * at 1/100th speed. */}
      {/* Three states for this slot, all in ONE callout to keep
        * the panel uncluttered (no stacked banners):
        *   (a) install just succeeded but backend still has the
        *       old torch in its module cache -> show "Restart
        *       Backend to activate" with a single primary button
        *   (b) torchInstallWarning is set (the +cpu wheel case
        *       and friends) -> show the warning + Install CUDA
        *       torch button + collapsible log panel
        *   (c) neither -> render nothing (the chip row below
        *       still announces engine / device state)
        *
        * State (a) takes priority because once a successful
        * install lands, the warning is meaningless until the
        * backend reloads -- showing both at once just confuses. */}
      {cudaTorchResult?.ok && cudaTorchResult.requiresRestart ? (
        <div className="callout" style={{ marginBottom: "0.6rem" }}>
          <strong>{t("runtimeBanner.cudaTorchInstalled", { defaultValue: "CUDA torch installed." })}</strong>{" "}
          {t("runtimeBanner.cudaTorchRestartHint", {
            defaultValue: "The running backend still has the old torch in its module cache. Restart the backend to activate the new wheel{index}.",
            index: cudaTorchResult.indexUrl
              ? ` (${cudaTorchResult.indexUrl.replace("https://download.pytorch.org/whl/", "")})`
              : "",
          })}
          <div style={{ marginTop: "0.5rem" }}>
            <button
              className="primary-button"
              type="button"
              onClick={() => onRestartServer()}
              disabled={busy}
            >
              {busyAction === "Restarting server..."
                ? t("runtimeBanner.restarting", { defaultValue: "Restarting..." })
                : t("runtimeBanner.restartBackend", { defaultValue: "Restart backend" })}
            </button>
          </div>
          <CudaTorchLogPanel result={cudaTorchResult ?? null} />
        </div>
      ) : imageRuntimeStatus.torchInstallWarning ? (
        <div className="callout error" style={{ marginBottom: "0.6rem" }}>
          <strong>{t("runtimeBanner.gpuNotActive", { defaultValue: "GPU acceleration not active." })}</strong>{" "}
          {imageRuntimeStatus.torchInstallWarning}
          {/* Inline remedy button + collapsible log. Only renders
            * when the warning is the "+cpu wheel" case (text
            * mentions "Install CUDA torch"); for "torch missing
            * entirely" the larger Install GPU runtime flow below
            * is the right remedy. */}
          {onInstallCudaTorch
            && imageRuntimeStatus.torchInstallWarning.includes("Install CUDA torch") ? (
            <div style={{ marginTop: "0.5rem" }}>
              <button
                className="primary-button"
                type="button"
                onClick={() => onInstallCudaTorch()}
                disabled={Boolean(installingCudaTorch) || !backendOnline}
              >
                {installingCudaTorch
                  ? t("runtimeBanner.installingCudaTorch", { defaultValue: "Installing CUDA torch..." })
                  : t("runtimeBanner.installCudaTorch", { defaultValue: "Install CUDA torch" })}
              </button>
              <CudaTorchLogPanel result={cudaTorchResult ?? null} />
            </div>
          ) : null}
        </div>
      ) : null}
      <div className="chip-row">
        <span className={`badge ${imageRuntimeStatus.realGenerationAvailable ? "success" : "warning"}`}>
          {imageRuntimeStatus.realGenerationAvailable
            ? t("runtimeBanner.realGenerationAvailable", { defaultValue: "Real local generation available" })
            : imageRuntimeStatus.activeEngine === "unavailable"
              ? t("runtimeBanner.runtimeUnavailable", { defaultValue: "Runtime unavailable" })
              : t("runtimeBanner.usingPlaceholder", { defaultValue: "Using placeholder outputs" })}
        </span>
        {imageRuntimeStatus.torchInstallWarning ? (
          <span className="badge danger" title={imageRuntimeStatus.torchInstallWarning}>
            {t("runtimeBanner.cpuFallback", { defaultValue: "CPU fallback" })}
          </span>
        ) : null}
        <span className="badge muted">{t("runtimeBanner.engineChip", { engine: imageRuntimeStatus.activeEngine, defaultValue: "Engine: {engine}" })}</span>
        {/* Prefer the actual-loaded device; fall back to the
          * predicted expectedDevice computed cheaply via
          * nvidia-smi + find_spec (no torch import). When
          * nothing is loaded yet the badge reads 'Device: cuda
          * (expected)' which tells the user what will happen on
          * first Generate instead of leaving them to guess. */}
        {(() => {
          const resolved =
            imageRuntimeStatus.device
            ?? (imageRuntimeStatus.expectedDevice
              ? t("runtimeBanner.deviceExpected", { device: imageRuntimeStatus.expectedDevice, defaultValue: "{device} (expected)" })
              : null);
          return resolved ? <span className="badge muted">{t("runtimeBanner.deviceChip", { device: resolved, defaultValue: "Device: {device}" })}</span> : null;
        })()}
      </div>
      {/* Torch upgrade nudge — renders only when real generation is
        * working (so the user's stable torch install isn't being
        * second-guessed) AND a newer wheel is on the matching cu{N}
        * index. The pill probes the backend itself on mount; this
        * banner just plugs in the restart-backend callback. */}
      {imageRuntimeStatus.realGenerationAvailable ? (
        <TorchUpgradePill
          backendOnline={backendOnline}
          onRestartBackend={onRestartServer}
          busy={busy}
        />
      ) : null}
      {/* FU-056 Phase 3: per-model accelerator install affordances.
        * Renders nothing when no accelerators apply to the variant
        * (SD1.5 / SDXL / non-DiT) or when real generation isn't
        * available yet (no point installing FLUX accelerators on a
        * box that can't even run FLUX). */}
      {imageRuntimeStatus.realGenerationAvailable && !hideBoosters ? (
        <MediaStudioBoosters
          selectedVariant={selectedImageVariant}
          nativeBackends={nativeBackends}
          hostSystem={hostSystem}
        />
      ) : null}
      {selectedImageVariant && imageRuntimeStatus.realGenerationAvailable ? (
        <div className="image-runtime-summary">
          <p className="muted-text">
            {selectedImageLoaded
              ? t("runtimeBanner.summaryLoaded", { selected: selectedImageVariant.name, defaultValue: "{selected} is loaded and ready to generate." })
              : imageRuntimeLoadedDifferentModel && loadedImageVariant
                ? t("runtimeBanner.summarySwap", {
                  loaded: loadedImageVariant.name,
                  selected: selectedImageVariant.name,
                  defaultValue: "{loaded} is loaded. Generating with {selected} will swap the pipeline.",
                })
                : selectedImageWillLoadOnGenerate
                  ? t("runtimeBanner.summaryNotLoaded", {
                    selected: selectedImageVariant.name,
                    defaultValue: "{selected} is installed locally but not loaded yet. The first generate will take longer while the diffusion pipeline warms up.",
                  })
                  : !selectedImageVariant.availableLocally
                    ? t("runtimeBanner.summaryNotInstalled", {
                      selected: selectedImageVariant.name,
                      defaultValue: "{selected} is not installed locally. Download it from the Models page to enable local generation.",
                    })
                    : t("runtimeBanner.summaryOnDemand", { defaultValue: "Model will load on demand when you generate." })}
          </p>
          {imageBusy && selectedImageWillLoadOnGenerate ? (
            <p className="busy-indicator"><span className="busy-dot" />{t("runtimeBanner.loadingModel", { defaultValue: "Loading model into memory..." })}</p>
          ) : null}
        </div>
      ) : null}
      {!imageRuntimeStatus.realGenerationAvailable ? (
        <>
          <div className="image-runtime-actions">
            {/* Two display modes for the same not-available state:
              * (a) Fresh / broken install → offer Install GPU runtime.
              * (b) Install just completed this session but backend
              *     hasn't been restarted yet → PYTHONPATH in the
              *     running backend is frozen from spawn time, so
              *     find_spec still can't see the freshly-installed
              *     torch. The user doesn't need to install again,
              *     they need to restart. Keep the restart button
              *     prominent and explain why. */}
            {gpuBundleJob?.phase === "done" && gpuBundleJob.requiresRestart ? (
              <>
                <p className="muted-text">
                  {t("runtimeBanner.gpuRuntimeInstalledIntro", { defaultValue: "GPU runtime installed to" })}{" "}
                  <code>{gpuBundleJob.targetDir ?? t("runtimeBanner.extrasFallback", { defaultValue: "extras" })}</code>.{" "}
                  {t("runtimeBanner.gpuRuntimeInstalledOutro", {
                    defaultValue: "The running backend still has its old import cache — click Restart backend to activate the new runtime, then image generation will use your GPU.",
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
                      ? t("runtimeBanner.restarting", { defaultValue: "Restarting..." })
                      : t("runtimeBanner.restartBackendToActivate", { defaultValue: "Restart backend to activate" })}
                  </button>
                </div>
              </>
            ) : (
              <>
                <p className="muted-text">
                  {engineUnknown ? imageRuntimeStatus.message : t("runtimeBanner.gpuRuntimeNeed", {
                    defaultValue: "Pictures need the image engine (about 2.5 GB). It installs once, into your own folder, so app updates keep it.",
                  })}
                </p>
                <div className="button-row">
                  {engineUnknown ? null : (
                    <button
                      className="primary-button"
                      type="button"
                      onClick={() => onInstallImageRuntime()}
                      disabled={installingImageRuntime || !backendOnline}
                    >
                      {installingImageRuntime
                        ? t("runtimeBanner.installing", { defaultValue: "Installing..." })
                        : t("runtimeBanner.installGpuRuntime", { defaultValue: "Install GPU runtime" })}
                    </button>
                  )}
                  <button className="secondary-button" type="button" onClick={() => onRestartServer()} disabled={busy}>
                    {busyAction === "Restarting server..."
                      ? t("runtimeBanner.restarting", { defaultValue: "Restarting..." })
                      : t("runtimeBanner.restartBackend", { defaultValue: "Restart backend" })}
                  </button>
                </div>
                <Disclosure id="image-runtime-parts" title={t("runtimeBanner.gpuRuntimeDetails", { defaultValue: "Details" })}>
                  <p className="muted-text">
                    {t("runtimeBanner.gpuRuntimeParts", {
                      defaultValue: "The image engine is torch, diffusers, accelerate and transformers. Restart backend picks up an engine that was installed while the app was running.",
                    })}
                  </p>
                </Disclosure>
              </>
            )}
          </div>
          <InstallLogPanel job={gpuBundleJob} />
        </>
      ) : null}
    </div>
  );
}
