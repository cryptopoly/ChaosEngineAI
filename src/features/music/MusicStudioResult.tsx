/**
 * Where the Music Studio shows what it made (D0173), for tracks and sounds alike: the newest item large (or one
 * picked from the strip) with Again and Vary as buttons and Open in Library in the menu, then this session's
 * other items and a way into the Library. A run in flight or a failed run shows above it (`status`);
 * `MusicRunError` is that failed run's callout, the same for both modes.
 */
import { useEffect, useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { StudioResultArea } from "../../components/studio/StudioResultArea";
import { summaryLine } from "../../components/studioSummary";
import type { MusicResult } from "../../types";
import type { UseSendToStoryboard } from "../storyboard/useSendToStoryboard";
import { MusicWeightCopyPanel } from "./MusicWeightCopyPanel";
import { MusicResultCard } from "./MusicResultCard";
import { clock, itemRevealPath, type MusicErrorInfo } from "./musicLogic";

export interface MusicStudioResultProps {
  /** "track" or "sound": the area's name and the empty sentence follow it. */
  kind: "track" | "sound";
  results: MusicResult[];
  running: boolean;
  libraryDir: string | null;
  storyboard: UseSendToStoryboard;
  /** Shows the finished file in the file manager; the button is hidden without it. */
  onRevealPath?: (path: string) => void;
  /** The run in flight or the failed run, shown above the result. */
  status?: ReactNode;
  emptyText: string;
  onAgain: (result: MusicResult) => void;
  onVary: (result: MusicResult) => void;
  onOpenLibrary: () => void;
}

export function MusicStudioResult({
  kind, results, running, libraryDir, storyboard, onRevealPath, status, emptyText, onAgain, onVary, onOpenLibrary,
}: MusicStudioResultProps) {
  const { t } = useTranslation("studio");
  const [picked, setPicked] = useState<string | null>(null);
  const newestId = results[0]?.item.id ?? null;
  // A new item takes the large slot, whatever was picked before.
  useEffect(() => setPicked(null), [newestId]);
  const shown = results.find((result) => result.item.id === picked) ?? results[0] ?? null;
  const revealPath = shown && onRevealPath ? itemRevealPath(libraryDir, shown.item) : undefined;

  return (
    <StudioResultArea
      label={
        kind === "sound"
          ? t("musicStudio.result.latestSound", { defaultValue: "Latest sound" })
          : t("musicStudio.result.latestTrack", { defaultValue: "Latest track" })
      }
      media={shown ? <MusicResultCard key={shown.item.id} result={shown} libraryDir={libraryDir} storyboard={storyboard} /> : null}
      caption={shown ? summaryLine([shown.item.caption, shown.item.modelName]) : undefined}
      status={status}
      actions={
        shown
          ? [
              {
                id: "again",
                label: t("musicStudio.result.again", { defaultValue: "Again" }),
                title: t("musicStudio.result.againTitle", { defaultValue: "Same settings, a new random seed." }),
                disabled: running,
                onSelect: () => onAgain(shown),
              },
              {
                id: "vary",
                label: t("musicStudio.result.vary", { defaultValue: "Vary" }),
                title: t("musicStudio.result.varyTitle", { defaultValue: "Same settings, the next seed ({seed}).", seed: shown.seed + 1 }),
                disabled: running,
                onSelect: () => onVary(shown),
              },
              ...(revealPath
                ? [{ id: "reveal", label: t("musicStudio.result.revealFile", { defaultValue: "Reveal file" }), onSelect: () => onRevealPath?.(revealPath) }]
                : []),
            ]
          : undefined
      }
      menu={shown ? [{ id: "library", label: t("musicStudio.result.openLibrary", { defaultValue: "Open in Library" }), onSelect: onOpenLibrary }] : undefined}
      recent={results.map((result) => ({
        id: result.item.id,
        label: result.item.title,
        thumb: (
          <span className="music-studio__tile">
            <strong>{result.item.title}</strong>
            <small>{clock(result.item.durationS ?? 0)}</small>
          </span>
        ),
      }))}
      selectedId={shown?.item.id ?? null}
      onSelect={setPicked}
      onOpenGallery={onOpenLibrary}
      galleryLabel={t("musicStudio.openLibrary", { defaultValue: "Open Library" })}
      emptyText={emptyText}
    />
  );
}

export interface MusicRunErrorProps {
  error: MusicErrorInfo;
  headline: string;
  /** A Retry button (the last run's settings are known). */
  canRetry: boolean;
  retryDisabled: boolean;
  onRetry: () => void;
  onOpenModels: () => void;
  /** Buttons only one mode has, e.g. Use a shorter length. */
  extra?: ReactNode;
}

/** A failed or cancelled run: the headline, the backend's detail, the fix buttons and the technical details. */
export function MusicRunError({ error, headline, canRetry, retryDisabled, onRetry, onOpenModels, extra }: MusicRunErrorProps) {
  const { t } = useTranslation("studio");
  const cancelled = error.kind === "cancelled";
  return (
    <div className={`callout ${cancelled ? "quiet" : "error"} music-studio__error`} role={cancelled ? "status" : "alert"}>
      <p>{headline}</p>
      {error.detail && error.kind !== "generic" && error.kind !== "offline" && !error.copy ? <p className="muted-text">{error.detail}</p> : null}
      {error.copy ? <MusicWeightCopyPanel info={error.copy} onDone={onRetry} /> : null}
      <div className="button-row">
        {extra}
        {error.kind === "notReady" ? (
          <button type="button" className="secondary-button" onClick={onOpenModels}>
            {t("musicStudio.openModels", { defaultValue: "Open Music and Audio Models" })}
          </button>
        ) : null}
        {!cancelled && canRetry ? (
          <button type="button" className="secondary-button" disabled={retryDisabled} onClick={onRetry}>
            {t("error.retry", { defaultValue: "Retry" })}
          </button>
        ) : null}
      </div>
      {!cancelled && error.technical ? (
        <details className="debug-details">
          <summary>{t("error.technicalDetails", { defaultValue: "Technical details" })}</summary>
          <pre className="install-log-terminal">{error.technical}</pre>
        </details>
      ) : null}
    </div>
  );
}
