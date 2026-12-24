/**
 * The Upscale tab in the Video group (FU-617, fast tier; D0145, quality tier) on the split Studio shell (UX declutter
 * phase 4): install the add-on on the first visit, then choose a video (its size, frame rate, length, sound and field
 * order are read with the probe), one upscaler tile and a size, and Start from the pinned cost strip. The result area
 * follows the job (cancel, resume, play or open the result) and lists the newest jobs to look at again. One job at a
 * time; the last job's id is remembered so a restart shows it with Resume.
 */
import { useEffect, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { PageHeaderActions } from "../../components/PageHeaderActions";
import { RunEstimateStrip, memoryRisk } from "../../components/RunEstimateStrip";
import { StudioShell } from "../../components/StudioShell";
import {
  cancelVideoUpscaleJob,
  fetchVideoOutputBlobUrl,
  getVideoUpscaleJob,
  listVideoUpscaleJobs,
  probeVideoUpscaleInput,
  resumeVideoUpscaleJob,
  startVideoUpscale,
  type VideoUpscaleJob,
  type VideoUpscaleProbe,
} from "../../api";
import { UpscaleInstallCard } from "./UpscaleInstallCard";
import { UpscaleOutputFolder } from "./UpscaleOutputFolder";
import { UpscaleResult } from "./UpscaleResult";
import { UpscaleSizeRow, sizeOffered } from "./UpscaleSizeRow";
import { UpscaleSourceField } from "./UpscaleSourceField";
import { UpscaleTiles } from "./UpscaleTiles";
import { useUpscaleMedia } from "./useUpscaleMedia";
import { useMfluxInstall } from "../../hooks/useMfluxInstall";
import { errorText } from "../../utils/errorText";
import { UPSCALE_POLL_MS, useUpscaleInstalls } from "./useUpscaleInstalls";
import {
  SIZE_CHOICES,
  deinterlaceDefault,
  isLive,
  missingModelIds,
  optionalDownloads,
  probeSize,
  qualityNeedGb,
  qualityOption,
  qualityRow,
  qualitySizeBlock,
  showInstallCard,
  sizeOption,
  sizeRequest,
  type SizeChoice,
  type UpscaleTier,
  type VideoSize,
} from "./upscaleLogic";
import { upscalerText } from "./upscalerText";
import { clearUpscaleRequest, peekUpscaleRequest, readLastJob, writeLastJob, type UpscaleSource } from "./upscaleSource";
import "./videoUpscale.css";

export interface VideoUpscaleTabProps {
  onRevealPath: (path: string) => void;
  onOpenPath: (path: string) => void;
  /** Opens the Video Gallery, where "Upscale this" on a clip hands it to this tab. */
  onOpenGallery?: () => void;
}

/** A playable URL of a Video Gallery clip (its file route needs the API token, so it comes as a blob URL). */
function useClipUrl(artifactId: string | null): string | null {
  const [url, setUrl] = useState<string | null>(null);
  useEffect(() => {
    setUrl(null);
    if (!artifactId) return undefined;
    let cancelled = false;
    let made: string | null = null;
    fetchVideoOutputBlobUrl(artifactId)
      .then((next) => {
        if (cancelled) {
          URL.revokeObjectURL(next);
          return;
        }
        made = next;
        setUrl(next);
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
      if (made) URL.revokeObjectURL(made);
    };
  }, [artifactId]);
  return url;
}

export function VideoUpscaleTab({ onRevealPath, onOpenPath, onOpenGallery }: VideoUpscaleTabProps) {
  const { t } = useTranslation("studio");
  const installs = useUpscaleInstalls();
  const mflux = useMfluxInstall(installs.refreshAddon);
  const { addon, models, modelId, qualityModels, qualityStatus, deinterlaceAvailable } = installs;
  const [source, setSource] = useState<UpscaleSource | null>(() => peekUpscaleRequest());
  const [pathInput, setPathInput] = useState(() => peekUpscaleRequest()?.path ?? "");
  const [previewSize, setPreviewSize] = useState<VideoSize | null>(null);
  const [sizeChoice, setSizeChoice] = useState<SizeChoice>("2x");
  const [deinterlace, setDeinterlace] = useState(false);
  const [probe, setProbe] = useState<VideoUpscaleProbe | null>(null);
  const [probing, setProbing] = useState(false);
  const [probeError, setProbeError] = useState<string | null>(null);
  const [probeRound, setProbeRound] = useState(0); // one more reads the same path again
  const [job, setJob] = useState<VideoUpscaleJob | null>(null);
  const [recent, setRecent] = useState<VideoUpscaleJob[]>([]);
  const [startError, setStartError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [tier, setTier] = useState<UpscaleTier>("fast");

  // The probe's size is the file's own; a Gallery clip's size and the preview's size hold until it answers.
  const sourceSize: VideoSize | null = probeSize(probe)
    ?? (source?.width && source?.height ? { width: source.width, height: source.height } : previewSize);

  // The Gallery's request is taken once the tab shows it; the last job is shown again after a restart.
  useEffect(() => {
    clearUpscaleRequest();
    const remembered = readLastJob();
    if (!remembered) return undefined;
    let cancelled = false;
    getVideoUpscaleJob(remembered.id)
      .then((found) => {
        if (!cancelled) setJob(found);
      })
      .catch(() => writeLastJob(null)); // gone (its film was deleted, or it never started)
    return () => {
      cancelled = true;
    };
  }, []);

  // The large item: the job picked or started here, else the newest one.
  const shown = job ?? recent[0] ?? null;
  const shownId = shown?.id ?? null;
  const jobLive = shown ? isLive(shown.state) : false;

  // Follow a live job.
  useEffect(() => {
    if (!shownId || !jobLive) return undefined;
    const timer = window.setInterval(() => {
      getVideoUpscaleJob(shownId).then(setJob).catch(() => undefined);
    }, UPSCALE_POLL_MS);
    return () => window.clearInterval(timer);
  }, [shownId, jobLive]);

  // The list follows the job: a new one, and every change of state (done, failed, cancelled).
  const jobId = job?.id ?? null;
  const jobState = job?.state ?? null;
  useEffect(() => {
    listVideoUpscaleJobs().then(setRecent).catch(() => undefined);
  }, [jobId, jobState]);

  const previewUrl = useClipUrl(source?.artifactId ?? null);
  const media = useUpscaleMedia(shown);

  // Read the file's own size, frame rate, length, sound and field order whenever the path changes.
  const sourcePath = source?.path ?? null;
  useEffect(() => {
    setProbe(null);
    setProbeError(null);
    setDeinterlace(false);
    if (!sourcePath) {
      setProbing(false);
      return undefined;
    }
    let cancelled = false;
    setProbing(true);
    probeVideoUpscaleInput(sourcePath)
      .then((found) => {
        if (cancelled) return;
        setProbe(found);
        setDeinterlace(deinterlaceDefault(found));
      })
      .catch((err: unknown) => {
        if (!cancelled) setProbeError(errorText(err));
      })
      .finally(() => {
        if (!cancelled) setProbing(false);
      });
    return () => {
      cancelled = true;
    };
  }, [sourcePath, probeRound]);

  const quality = qualityRow(qualityModels, qualityStatus);
  const qualityChosen = tier === "quality" && quality !== null;
  const sizeQuality = qualityChosen ? quality : null;

  // Keep the size choice on one that is offered for this source and upscaler (the first one, 2x when it can run).
  useEffect(() => {
    setSizeChoice((current) =>
      sizeOffered(current, sourceSize, sizeQuality) ? current : SIZE_CHOICES.find((choice) => sizeOffered(choice, sourceSize, sizeQuality)) ?? "2x");
  }, [sourceSize?.width, sourceSize?.height, sizeQuality]); // eslint-disable-line react-hooks/exhaustive-deps

  const choosePath = (path: string) => {
    const trimmed = path.trim();
    setPathInput(trimmed);
    setPreviewSize(null);
    setStartError(null);
    setProbeRound((round) => round + 1);
    // The same path again: the video stays (a clip from the Gallery keeps its preview) and is read once more.
    setSource((current) => (!trimmed ? null : current?.path === trimmed ? current : { path: trimmed }));
  };

  const sizePart = sizeRequest(sizeChoice, sourceSize);
  const chosenSize = sizeOption(sizeChoice, sourceSize).size;
  const selectedModel = models.find((model) => model.id === modelId) ?? null;
  const modelOk = qualityChosen
    ? Boolean(quality?.qualityFit.offered && qualityStatus?.installed) && qualitySizeBlock(chosenSize, quality!) === null
    : selectedModel ? qualityOption(selectedModel).selectable && !addon?.needsGpuRuntime : false;
  const startModelId = qualityChosen ? quality?.id ?? null : modelId;
  const canStart = Boolean(source?.path) && !probeError && modelOk && sizePart !== null && !jobLive && !busy && Boolean(addon?.installed);

  const start = () => {
    if (!source || !startModelId || !sizePart) return;
    setBusy(true);
    setStartError(null);
    setActionError(null);
    startVideoUpscale({ inputPath: source.path, modelId: startModelId, ...sizePart, deinterlace: deinterlace && deinterlaceAvailable })
      .then((started) => {
        setJob(started);
        writeLastJob({ id: started.id, source });
      })
      .catch((err: unknown) => setStartError(errorText(err)))
      .finally(() => setBusy(false));
  };

  const cancel = (target: VideoUpscaleJob) => {
    setBusy(true);
    setActionError(null);
    cancelVideoUpscaleJob(target.id)
      .then(() => getVideoUpscaleJob(target.id).then(setJob))
      .catch((err: unknown) => setActionError(errorText(err)))
      .finally(() => setBusy(false));
  };

  const resumeJob = (target: VideoUpscaleJob) => {
    setJob(target); // an error then shows over its view
    setBusy(true);
    setActionError(null);
    resumeVideoUpscaleJob(target.id)
      .then(setJob)
      .catch((err: unknown) => setActionError(errorText(err)))
      .finally(() => setBusy(false));
  };

  const inspect = (target: VideoUpscaleJob) => {
    setJob(target);
    setActionError(null);
  };

  const dismiss = () => {
    setJob(null);
    setActionError(null);
    writeLastJob(null);
  };

  const shownModel = shown ? [...models, ...qualityModels].find((model) => model.id === shown.modelId) ?? null : null;
  const licence = useMemo(() => {
    const row = models.find((model) => model.default) ?? models[0];
    return row ? { licence: row.licence.name, note: row.licenceNote } : null;
  }, [models]);
  const missing = addon ? missingModelIds(addon) : [];

  // The cost strip's memory: the fast row's fit, or the quality tier's need for this size on this card.
  const peakGb = qualityChosen && quality ? (chosenSize ? qualityNeedGb(chosenSize, quality) : null) : selectedModel?.fit?.needGb ?? null;
  const totalGb = qualityChosen && quality ? quality.qualityFit.cardGb : selectedModel?.fit?.usableGb ?? null;
  const basis = qualityChosen && quality ? quality.fit?.basis ?? null : selectedModel?.fit?.basis ?? null;

  const header = (
    <>
      {installs.addonError ? (
        <p className="error-text">
          {t("videoUpscale.statusFailed", { defaultValue: "Could not read the upscaler status: {error}", error: installs.addonError })}
        </p>
      ) : null}
      {addon && showInstallCard(addon) ? (
        <UpscaleInstallCard
          status={addon}
          licence={licence?.licence ?? null}
          licenceNote={licence?.note ?? null}
          requestError={installs.installError}
          onInstall={() => installs.install(missingModelIds(addon))}
        />
      ) : null}
    </>
  );

  const inputs = addon?.installed ? (
    <div className="image-form-stack video-upscale-form">
      <UpscaleSourceField
        pathInput={pathInput}
        onPathInput={setPathInput}
        source={source}
        onChoose={choosePath}
        previewUrl={previewUrl}
        onPreviewSize={setPreviewSize}
        sourceSize={sourceSize}
        probe={probe}
        probing={probing}
        probeError={probeError}
      />
      <UpscaleTiles
        models={models}
        modelId={modelId}
        tier={tier}
        quality={quality}
        qualityStatus={qualityStatus}
        qualityRequestError={installs.qualityInstallError}
        missing={missing}
        optionalDownloads={optionalDownloads(addon)}
        mfluxReady={addon?.mfluxReady !== false}
        mflux={mflux}
        onDownloadOptional={(id) => installs.install([id])}
        installRunning={addon.job.running}
        onFast={(id) => {
          setTier("fast");
          installs.setModelId(id);
        }}
        onQuality={() => setTier("quality")}
        onDownloadMissing={() => installs.install(missing)}
        onInstallQuality={installs.installQuality}
        onCancelQualityInstall={installs.cancelQualityInstall}
      />
      <UpscaleSizeRow sizeChoice={sizeChoice} onSize={setSizeChoice} sourceSize={sourceSize} quality={sizeQuality} hasSource={Boolean(source)} />
      <div className="control-stack">
        <label className="check-row">
          <input
            type="checkbox"
            checked={deinterlace && deinterlaceAvailable}
            disabled={!deinterlaceAvailable}
            onChange={(event) => setDeinterlace(event.target.checked)}
          />
          <span>
            {t("videoUpscale.deinterlace", {
              defaultValue: "Deinterlace first (for TV or tape recordings that show comb-like lines on movement)",
            })}
          </span>
        </label>
        {!deinterlaceAvailable ? (
          <p className="muted-text">
            {t("videoUpscale.deinterlaceUnavailable", {
              defaultValue: "Deinterlacing is not available: the video tools on this computer cannot do it.",
            })}
          </p>
        ) : probe?.interlaced === true ? (
          <p className="muted-text">
            {t("videoUpscale.probe.interlaced", { defaultValue: "This video looks interlaced, so the box is ticked." })}
          </p>
        ) : null}
      </div>
      <UpscaleOutputFolder />
    </div>
  ) : null;

  const estimate = addon?.installed ? (
    <div className="video-upscale__estimate">
      <RunEstimateStrip
        hideUnknown
        seconds={null}
        peakGb={peakGb}
        totalGb={totalGb}
        diskMb={null}
        basis={basis}
        risk={memoryRisk(peakGb, totalGb, "safe")}
        action={
          <button type="button" className="primary-button" disabled={!canStart} onClick={start}>
            {t("videoUpscale.start", { defaultValue: "Start upscaling" })}
          </button>
        }
      />
      {jobLive ? (
        <p className="muted-text">{t("videoUpscale.oneAtATime", { defaultValue: "One upscale at a time: wait for this one or cancel it." })}</p>
      ) : !source ? (
        <p className="muted-text">{t("videoUpscale.chooseFirst", { defaultValue: "Choose a video to start." })}</p>
      ) : null}
      {startError ? <p className="error-text">{startError}</p> : null}
    </div>
  ) : null;

  return (
    <div className="content-grid image-page-grid video-upscale-page">
      {onOpenGallery ? (
        <PageHeaderActions>
          <button type="button" className="secondary-button" onClick={onOpenGallery}>
            {t("videoUpscale.header.gallery", { defaultValue: "Gallery" })}
          </button>
        </PageHeaderActions>
      ) : null}
      <div className="span-2 video-upscale">
        <StudioShell
          studioId="video-upscale"
          layout="split"
          header={header}
          inputs={inputs}
          estimate={estimate}
          results={
            <UpscaleResult
              job={shown}
              picked={job !== null}
              recent={recent}
              modelLabel={shownModel ? upscalerText(shownModel, t).label : null}
              media={media}
              busy={busy}
              actionError={actionError}
              onSelect={inspect}
              onCancel={cancel}
              onResume={resumeJob}
              onOpen={(target) => onOpenPath(target.output)}
              onReveal={(target) => onRevealPath(target.output)}
              onDismiss={dismiss}
            />
          }
        />
      </div>
    </div>
  );
}
