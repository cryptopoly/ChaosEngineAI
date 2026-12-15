/**
 * One finished track or sound, as the Studio's result area shows it: the title with its length (and "Loop" for a
 * seamless sound), Send to storyboard beside it, the player with waveform and loop, and the measured line. Save
 * to Library is automatic (the backend saves every item); Open in Library, Again and Vary are the result area's
 * own buttons and menu (`MusicStudioResult`).
 */
import { useTranslation } from "react-i18next";
import { formatDuration } from "../../components/RunEstimateStrip";
import { AudioPlayer } from "../../components/AudioPlayer";
import { SendToStoryboardMenu } from "../../components/SendToStoryboardMenu";
import type { UseSendToStoryboard } from "../storyboard/useSendToStoryboard";
import type { MusicResult } from "../../types";
import { clock, itemFilePath, megabytes } from "./musicLogic";
import { useTrackAudio } from "./useTrackAudio";

export interface MusicResultCardProps {
  result: MusicResult;
  libraryDir: string | null;
  storyboard: UseSendToStoryboard;
}

export function MusicResultCard({ result, libraryDir, storyboard }: MusicResultCardProps) {
  const { t } = useTranslation("studio");
  const { item } = result;
  const sound = item.kind === "sound";
  const duration = item.durationS ?? 0;
  const audio = useTrackAudio(item.id, duration);
  const time = result.jobSeconds != null ? formatDuration(t as unknown as Parameters<typeof formatDuration>[0], result.jobSeconds) : null;
  const line = [
    time ? t("musicStudio.result.doneIn", { defaultValue: "Done in {time}", time }) : t("musicStudio.result.done", { defaultValue: "Done" }),
    megabytes(item.sizeBytes),
    t("musicStudio.result.seed", { defaultValue: "seed {seed}", seed: result.seed }),
  ]
    .filter(Boolean)
    .join(" · ");
  const send = { kind: sound ? ("sfx" as const) : ("music" as const), path: itemFilePath(libraryDir, item), label: item.title, seconds: duration || null };

  return (
    <article className="music-result" aria-label={item.title}>
      <div className="music-result__head">
        <strong className="music-result__title">{item.title}</strong>
        <span className="muted-text">
          {item.loop ? `${t("musicStudio.sounds.loopBadge", { defaultValue: "Loop" })} · ` : ""}
          {clock(duration)}
        </span>
        <SendToStoryboardMenu
          item={send}
          projects={storyboard.projects}
          loaded={storyboard.loaded}
          busy={storyboard.busy}
          enabled={storyboard.enabled}
          notice={storyboard.notice}
          onOpen={() => void storyboard.loadProjects()}
          onSend={(projectId, target) => storyboard.send(send, projectId, target)}
          onDismissNotice={storyboard.dismissNotice}
        />
      </div>
      {audio.url ? (
        <AudioPlayer src={audio.url} durationS={duration} peaks={audio.peaks} loop={Boolean(item.loop)} label={item.title} />
      ) : (
        <p className="muted-text music-result__loading" role="status">
          {audio.failed
            ? t("musicStudio.result.audioFailed", { defaultValue: "The audio file could not be loaded." })
            : t("musicStudio.result.audioLoading", { defaultValue: "Loading the audio…" })}
        </p>
      )}
      <p className="muted-text music-result__line">{line}</p>
      {item.exportError ? (
        <p className="muted-text music-result__line" role="status">
          {t("musicStudio.result.copyFailed", { defaultValue: "The copy in your folder could not be saved: {reason}", reason: item.exportError })}
        </p>
      ) : null}
    </article>
  );
}
