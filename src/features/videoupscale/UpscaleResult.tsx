/**
 * Where the Upscale tab shows its jobs (UX declutter phase 4): the picked job, else the newest, large (progress, or
 * the before and after when done), with the buttons its state allows as the result area's actions (Cancel, Resume,
 * Open the result, Show in folder, and Play the result for a long film; Close in the menu), and the newest 20 jobs, over a
 * restart of the backend too, as a strip to look at again or resume.
 */
import type { TFunction } from "i18next";
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { fetchVideoUpscaleFrameUrl } from "../../api";
import { StudioResultArea, type StudioResultAction } from "../../components/studio/StudioResultArea";
import type { VideoUpscaleJob, VideoUpscaleState } from "../../api/videoUpscale";
import { UpscaleJobView } from "./UpscaleJobCard";
import { fileNameOf, isLive, jobButtons, percentDone, type UpscaleMediaView } from "./upscaleLogic";

/** A state in one or two words, for a strip tile. */
export function stateLabel(state: VideoUpscaleState, t: TFunction<"studio">): string {
  switch (state) {
    case "queued":
      return t("videoUpscale.recent.queued", { defaultValue: "Waiting" });
    case "running":
      return t("videoUpscale.recent.running", { defaultValue: "Upscaling" });
    case "done":
      return t("videoUpscale.recent.done", { defaultValue: "Done" });
    case "failed":
      return t("videoUpscale.recent.failed", { defaultValue: "Failed" });
    case "cancelled":
      return t("videoUpscale.recent.cancelled", { defaultValue: "Cancelled" });
    case "interrupted":
    default:
      return t("videoUpscale.recent.interrupted", { defaultValue: "Stopped" });
  }
}

/** A strip tile: the finished video's first frame when there is one, else the file name; the state stays under it. */
function JobTile({ job }: { job: VideoUpscaleJob }) {
  const { t } = useTranslation("studio");
  const [frame, setFrame] = useState<string | null>(null);
  const done = job.state === "done";
  useEffect(() => {
    setFrame(null);
    if (!done) return undefined;
    let cancelled = false;
    let made: string | null = null;
    fetchVideoUpscaleFrameUrl(job.id, "output")
      .then((url) => {
        if (cancelled) {
          if (url) URL.revokeObjectURL(url);
          return;
        }
        made = url;
        setFrame(url);
      })
      .catch(() => undefined); // the film is gone: the text tile stays
    return () => {
      cancelled = true;
      if (made) URL.revokeObjectURL(made);
    };
  }, [job.id, done]);
  const target = t("videoUpscale.job.target", { defaultValue: "to {width} × {height}", width: job.width, height: job.height });
  const state = `${stateLabel(job.state, t)}${isLive(job.state) ? ` · ${percentDone(job)}%` : ""}`;
  if (frame) {
    return (
      <span className="video-upscale__tile video-upscale__tile--frame" data-state={job.state} title={`${job.input}\n${target}`}>
        <img src={frame} alt="" />
        <small>{state}</small>
      </span>
    );
  }
  return (
    <span className="video-upscale__tile" data-state={job.state} title={job.input}>
      <strong>{fileNameOf(job.input)}</strong>
      <small>{target}</small>
      <small>{state}</small>
    </span>
  );
}

export type UpscaleActionId = "cancel" | "resume" | "open" | "play" | "reveal" | "dismiss";

/** The result area's actions for a job, in order: the first three are buttons, the rest go in the menu. */
export function upscaleActionIds(job: Pick<VideoUpscaleJob, "state" | "resumable">, picked: boolean): UpscaleActionId[] {
  const buttons = jobButtons(job);
  const ids: Array<UpscaleActionId | false> = [
    buttons.cancel && "cancel",
    buttons.resume && "resume",
    buttons.open && "open",
    buttons.reveal && "reveal",
    buttons.open && "play",
    buttons.dismiss && picked && "dismiss",
  ];
  return ids.filter((id): id is UpscaleActionId => id !== false);
}

export interface UpscaleResultProps {
  /** The job shown large: the picked one, else the newest. */
  job: VideoUpscaleJob | null;
  /** Whether `job` was picked (or started) here; only a picked job can be closed. */
  picked: boolean;
  recent: VideoUpscaleJob[];
  modelLabel: string | null;
  media: UpscaleMediaView & { play: () => void };
  /** A request (cancel, resume) is in flight. */
  busy: boolean;
  actionError: string | null;
  onSelect: (job: VideoUpscaleJob) => void;
  onCancel: (job: VideoUpscaleJob) => void;
  onResume: (job: VideoUpscaleJob) => void;
  onOpen: (job: VideoUpscaleJob) => void;
  onReveal: (job: VideoUpscaleJob) => void;
  onDismiss: () => void;
}

export function UpscaleResult({
  job, picked, recent, modelLabel, media, busy, actionError, onSelect, onCancel, onResume, onOpen, onReveal, onDismiss,
}: UpscaleResultProps) {
  const { t } = useTranslation("studio");
  const actionFor = (id: UpscaleActionId, target: VideoUpscaleJob): StudioResultAction => {
    switch (id) {
      case "cancel":
        return { id, label: t("videoUpscale.job.cancel", { defaultValue: "Cancel" }), disabled: busy, onSelect: () => onCancel(target) };
      case "resume":
        return { id, label: t("videoUpscale.job.resume", { defaultValue: "Resume" }), disabled: busy, onSelect: () => onResume(target) };
      case "open":
        return { id, label: t("videoUpscale.job.open", { defaultValue: "Open the result" }), onSelect: () => onOpen(target) };
      case "play":
        return {
          id,
          label: media.playState === "loading"
            ? t("videoUpscale.job.playLoading", { defaultValue: "Loading the video…" })
            : t("videoUpscale.job.play", { defaultValue: "Play the result" }),
          disabled: media.playState === "loading",
          onSelect: media.play,
        };
      case "reveal":
        return { id, label: t("videoUpscale.job.reveal", { defaultValue: "Show in folder" }), onSelect: () => onReveal(target) };
      case "dismiss":
      default:
        return { id, label: t("videoUpscale.job.dismiss", { defaultValue: "Close" }), disabled: busy, onSelect: onDismiss };
    }
  };
  // The strip's list is read when a job changes state; the job shown large is newer, so its tile shows the same progress.
  const strip = recent.map((item) => (item.id === job?.id ? job : item));
  const actions = job ? upscaleActionIds(job, picked).filter((id) => id !== "play" || !media.playUrl).map((id) => actionFor(id, job)) : [];

  return (
    <StudioResultArea
      label={t("videoUpscale.result.label", { defaultValue: "Latest upscale" })}
      media={job ? <UpscaleJobView key={job.id} job={job} modelLabel={modelLabel} media={media} /> : null}
      status={actionError ? <p className="error-text">{actionError}</p> : undefined}
      actions={actions}
      buttonLimit={3}
      recent={strip.map((item) => ({
        id: item.id,
        label: fileNameOf(item.input),
        thumb: <JobTile job={item} />,
      }))}
      selectedId={job?.id ?? null}
      onSelect={(id) => {
        const found = strip.find((item) => item.id === id);
        if (found) onSelect(found);
      }}
      emptyText={t("videoUpscale.result.empty", { defaultValue: "Choose a video and press Start upscaling. The new video shows here." })}
    />
  );
}
