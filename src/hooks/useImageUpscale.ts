/**
 * The image Upscale action: which picture the dialog is open on, whether the upscaler is installed, and the run.
 * A run is an image job like any other, so it fills the same progress dialog, and Cancel is the same button.
 */
import { useEffect, useState, type Dispatch, type SetStateAction } from "react";
import { getImageRuntime, getImageUpscaleStatus, upscaleImage } from "../api";
import type { DownloadStatus } from "../api";
import type { ImageGenerationRunInfo } from "../components/ImageGenerationModal";
import { withNewOutputs } from "../features/image/galleryActions";
import { upscaleSourceOf, type ImageUpscaleSource } from "../features/image/upscaleLogic";
import type { ImageOutputArtifact, ImageRuntimeStatus, ImageUpscaleStatus } from "../types";
import { isTransientNetworkError } from "../utils";
import { beginOwnRun, endOwnRun } from "../utils/ownRun";
import { useSdcppChanges } from "./useSdcppInstall";

export interface ImageUpscaleDeps {
  activeImageDownloads: Record<string, DownloadStatus>;
  setError: (message: string | null) => void;
  setImageOutputs: Dispatch<SetStateAction<ImageOutputArtifact[]>>;
  setImageRuntimeStatus: (status: ImageRuntimeStatus) => void;
  setImageBusyLabel: (label: string | null) => void;
  setShowImageGenerationModal: (show: boolean) => void;
  setImageGenerationStartedAt: (at: number | null) => void;
  setImageGenerationError: (message: string | null) => void;
  setImageGenerationCancelled: (value: boolean) => void;
  setImageGenerationCancelling: (value: boolean) => void;
  setImageGenerationArtifacts: (artifacts: ImageOutputArtifact[]) => void;
  setSelectedImageGenerationArtifactId: (id: string | null) => void;
  setImageGenerationRunInfo: (info: ImageGenerationRunInfo) => void;
  /** The run the dialog's Cancel stops. */
  imageRunIdRef: { current: string | null };
}

export function useImageUpscale(deps: ImageUpscaleDeps) {
  const [open, setOpen] = useState(false);
  const [source, setSource] = useState<ImageUpscaleSource | null>(null);
  const [status, setStatus] = useState<ImageUpscaleStatus | null>(null);
  const [statusError, setStatusError] = useState<string | null>(null);
  const download = status ? deps.activeImageDownloads[status.model.repo] : undefined;

  // Read again when a download of the upscaler or an install of its engine ends, so the dialog goes on without reopening.
  const engineChanges = useSdcppChanges();
  useEffect(() => {
    if (!open) return undefined;
    let stale = false;
    getImageUpscaleStatus()
      .then((value) => {
        if (stale) return;
        setStatus(value);
        setStatusError(null);
      })
      .catch((err: unknown) => {
        if (!stale) setStatusError(err instanceof Error ? err.message : String(err));
      });
    return () => {
      stale = true;
    };
  }, [open, download?.state, engineChanges]);

  /** Open the dialog on a saved picture, or empty so a file can be picked. */
  function openUpscale(artifact?: ImageOutputArtifact) {
    setSource(artifact ? upscaleSourceOf(artifact) : null);
    setOpen(true);
  }

  async function startUpscale(scale: number) {
    if (!source) return;
    setOpen(false);
    const name = status?.model.name ?? "";
    const runId = beginOwnRun("image");
    deps.imageRunIdRef.current = runId;
    let answered = true;
    deps.setShowImageGenerationModal(true);
    deps.setImageGenerationStartedAt(Date.now());
    deps.setImageGenerationError(null);
    deps.setImageGenerationCancelled(false);
    deps.setImageGenerationCancelling(false);
    deps.setImageGenerationArtifacts([]);
    deps.setSelectedImageGenerationArtifactId(null);
    deps.setImageGenerationRunInfo({
      modelName: name, prompt: source.name, batchSize: 1, steps: 1, needsPipelineLoad: true, upscale: true, runId,
      retry: () => void startUpscale(scale),
    });
    deps.setImageBusyLabel(name);
    try {
      const response = await upscaleImage(
        source.artifactId ? { artifactId: source.artifactId, scale, runId } : { path: source.path, scale, runId },
      );
      deps.setImageOutputs((current) => withNewOutputs(response.artifacts, current));
      if (response.runtime) deps.setImageRuntimeStatus(response.runtime);
      deps.setImageGenerationArtifacts(response.artifacts);
      deps.setSelectedImageGenerationArtifactId(response.artifacts[0]?.artifactId ?? null);
      deps.setError(null);
    } catch (err) {
      answered = !isTransientNetworkError(err);
      const message = err instanceof Error ? err.message : String(err);
      if (message === "cancelled") {
        deps.setImageGenerationCancelled(true);
        void getImageRuntime().then(deps.setImageRuntimeStatus).catch(() => undefined);
      } else {
        deps.setImageGenerationError(message);
      }
    } finally {
      if (answered) endOwnRun("image", runId);
      deps.setImageBusyLabel(null);
      deps.setImageGenerationStartedAt(null);
      deps.setImageGenerationCancelling(false);
    }
  }

  return { open, source, setSource, status, statusError, download, openUpscale, closeUpscale: () => setOpen(false), startUpscale };
}

export type ImageUpscale = ReturnType<typeof useImageUpscale>;
