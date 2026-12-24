/**
 * The Editor tab (D0224): cut your own videos, pictures and music into one film. Empty, it is one big "Add files"
 * area (button or drop). With files it shows the film player (the rough cut, playing light preview copies of big
 * clips), the clips in order, the selected clip's settings, the music, and Export MP4 / Save as variant. Video tools
 * (FFmpeg) are not bundled: when they are missing the install prompt says so, before anything is added.
 */
import { isTauri } from "@tauri-apps/api/core";
import { useCallback, useEffect, useMemo, useRef, useState, type DragEvent } from "react";
import { useTranslation } from "react-i18next";
import { PauseIcon, PlayIcon, PlusIcon } from "../../../components/icons/ActionIcons";
import type { StoryboardProject, StoryboardTimeline } from "../../../types";
import { useVideoTools } from "../../videotools/useVideoTools";
import { VideoToolsPrompt } from "../../videotools/VideoToolsPrompt";
import { exportSize } from "../mixer/mixerLogic";
import { RoughCutFailed, RoughCutStage } from "../preview/RoughCutStage";
import { buildRoughCut, captionAt, pieceIndexAt } from "../preview/roughCutLogic";
import { useRoughCut } from "../preview/useRoughCut";
import type { ProjectTabId } from "../projectRoute";
import type { UseStoryboardResult } from "../useStoryboard";
import type { UseStoryboardRenderResult } from "../useStoryboardRender";
import { ClipPanel } from "./ClipPanel";
import { ClipStrip } from "./ClipStrip";
import { MEDIA_ACCEPT, formatClock, shotAt, withPreviewCopies } from "./editorLogic";
import { FinishPanel } from "./FinishPanel";
import { MusicPanel } from "./MusicPanel";
import { useAddFiles, usePreviewCopies } from "./useEditorMedia";
import "./editor.css";

export interface EditorTabProps {
  story: UseStoryboardResult;
  project: StoryboardProject;
  timeline: StoryboardTimeline;
  render: UseStoryboardRenderResult;
  dataDirectory?: string;
  onTab: (tab: ProjectTabId) => void;
}

export function EditorTab({ story, project, timeline, render, dataDirectory, onTab }: EditorTabProps) {
  const { t } = useTranslation("studio");
  const videoTools = useVideoTools(true, () => render.clearError());
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [dropOver, setDropOver] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);
  const selectedRef = useRef(selectedId);
  selectedRef.current = selectedId;
  const projectRef = useRef(project);
  projectRef.current = project;
  // New files go after the selected clip, or at the end.
  const insertAt = useCallback(() => {
    const index = projectRef.current.shots.findIndex((s) => s.id === selectedRef.current);
    return index >= 0 ? index + 1 : undefined;
  }, []);
  const files = useAddFiles(story, insertAt);
  const copies = usePreviewCopies(project, true);
  const base = useMemo(() => buildRoughCut(project, timeline, { brand: false }), [project, timeline]);
  const { cut, waiting } = useMemo(() => withPreviewCopies(base, copies), [base, copies]);
  const player = useRoughCut(project.id, cut);
  const size = exportSize(project.defaults, project.defaults.exportPreset, true);
  const empty = project.shots.length === 0 && project.audio.length === 0;
  const busy = story.busy || files.state.adding || files.state.uploading !== null;
  const selected = project.shots.find((s) => s.id === selectedId) ?? null;

  // A selection that is gone (removed, undone) is dropped.
  useEffect(() => {
    if (selectedId && !project.shots.some((s) => s.id === selectedId)) setSelectedId(null);
  }, [project.shots, selectedId]);

  const pick = useCallback(async () => {
    files.clear();
    const title = t("editor.add", { defaultValue: "Add videos, pictures and music" });
    if (!(await files.pickWithDialog(title).catch(() => false))) fileInput.current?.click();
  }, [files, t]);

  const select = (shotId: string) => {
    setSelectedId(shotId);
    const span = timeline.shots.find((s) => s.id === shotId);
    if (span && !player.playing) player.seek(span.start + Math.min(0.05, span.duration / 2));
  };

  const onDrop = (event: DragEvent) => {
    setDropOver(false);
    if (!event.dataTransfer?.files?.length) return;
    event.preventDefault();
    if (!isTauri()) void files.addBrowserFiles(Array.from(event.dataTransfer.files)); // the desktop sends paths itself
  };
  const dropProps = {
    onDragOver: (event: DragEvent) => {
      if (!Array.from(event.dataTransfer?.types ?? []).includes("Files")) return;
      event.preventDefault();
      setDropOver(true);
    },
    onDragLeave: (event: DragEvent) => event.currentTarget === event.target && setDropOver(false),
    onDrop,
  };

  const status = files.state.uploading
    ? t("editor.uploading", { defaultValue: "Sending files: {done} of {total}", ...files.state.uploading })
    : files.state.adding
      ? t("editor.adding", { defaultValue: "Adding your files…" })
      : null;
  const current = cut.pieces[pieceIndexAt(cut, player.timeS)];
  const playheadShot = shotAt(timeline.shots, player.timeS);

  const prompt = (
    <VideoToolsPrompt
      status={videoTools.status}
      busy={videoTools.busy}
      percent={videoTools.percent}
      error={videoTools.error}
      forced={render.needsVideoTools}
      onInstall={() => void videoTools.install()}
      onChooseFile={(path) => void videoTools.chooseFile(path)}
      onDismissError={videoTools.clearError}
    />
  );
  const notes = (
    <>
      {status ? <p className="muted-text" role="status">{status}</p> : null}
      {files.state.refused.length ? (
        <p className="muted-text" role="status">
          {t("editor.refused", {
            defaultValue: "Left out (not a video, picture or sound file): {names}",
            names: files.state.refused.slice(0, 5).join(", ") + (files.state.refused.length > 5 ? "…" : ""),
          })}
        </p>
      ) : null}
      {files.state.broken.length ? (
        <p className="muted-text" role="status">
          {t("filmSteps.editor.broken", {
            defaultValue: "Could not be read and left out: {names}",
            names: files.state.broken.slice(0, 5).join(", ") + (files.state.broken.length > 5 ? "…" : ""),
          })}
        </p>
      ) : null}
      {files.state.error ? <p className="error-text" role="alert">{files.state.error}</p> : null}
    </>
  );
  const input = (
    <input
      ref={fileInput}
      type="file"
      multiple
      accept={MEDIA_ACCEPT}
      className="sr-only"
      tabIndex={-1}
      aria-label={t("editor.add", { defaultValue: "Add videos, pictures and music" })}
      onChange={(event) => {
        const chosen = Array.from(event.target.files ?? []);
        event.target.value = "";
        if (chosen.length) void files.addBrowserFiles(chosen);
      }}
    />
  );

  if (empty) {
    return (
      <div className="editor" {...dropProps}>
        {prompt}
        <div className={`editor-empty${dropOver || files.desktopDragOver ? " is-over" : ""}`}>
          <h2>{t("editor.empty.title", { defaultValue: "Make a film from your own files" })}</h2>
          <p className="muted-text">
            {t("editor.empty.body", {
              defaultValue: "Add your videos, pictures and a song in one go. They line up in the order you pick them; then trim, reorder and export an MP4.",
            })}
          </p>
          <button type="button" className="primary-button editor-empty__button" disabled={busy} onClick={() => void pick()}>
            <PlusIcon /> {t("editor.add", { defaultValue: "Add videos, pictures and music" })}
          </button>
          <p className="muted-text">{t("editor.empty.drop", { defaultValue: "Or drop files here." })}</p>
          {notes}
        </div>
        {input}
      </div>
    );
  }

  return (
    <div className={`editor${dropOver || files.desktopDragOver ? " is-over" : ""}`} {...dropProps}>
      {prompt}
      <div className="editor__top">
        <div className="editor__player">
          <RoughCutStage
            cut={cut}
            player={player}
            width={size.width}
            height={size.height}
            caption={captionAt(cut, player.timeS)}
            current={current}
            shotLabel={(piece) =>
              waiting.has(piece.shotId)
                ? t("editor.preparing", { defaultValue: "Making a light preview copy…" })
                : piece.title || t("board.shot.untitled", { defaultValue: "Shot {n}", n: piece.index + 1 })
            }
            className="editor__stage"
          />
          <div className="editor__transport">
            <button
              type="button"
              className="icon-button editor__play"
              disabled={!player.ready || cut.total <= 0}
              aria-label={player.playing ? t("mixer.transport.pause", { defaultValue: "Pause" }) : t("mixer.transport.play", { defaultValue: "Play" })}
              onClick={player.toggle}
            >
              {player.playing ? <PauseIcon /> : <PlayIcon />}
            </button>
            <input
              type="range"
              className="editor__scrub"
              min={0}
              max={Math.max(0.01, cut.total)}
              step={0.04}
              value={Math.min(player.timeS, cut.total)}
              aria-label={t("editor.playhead", { defaultValue: "Playhead" })}
              onChange={(event) => player.seek(Number(event.target.value))}
            />
            <span className="editor__time">{formatClock(player.timeS)} / {formatClock(cut.total)}</span>
          </div>
          <RoughCutFailed failed={player.load.failed} />
          {waiting.size ? (
            <p className="muted-text" role="status">
              {t("editor.copies", {
                defaultValue: "{n, plural, one {Making a light preview copy of # big clip so it plays smoothly. The export uses the original.} other {Making light preview copies of # big clips so they play smoothly. The export uses the originals.}}",
                n: waiting.size,
              })}
            </p>
          ) : null}
        </div>
        <aside className="editor__side">
          {selected ? (
            <ClipPanel
              key={selected.id}
              shot={selected}
              index={project.shots.indexOf(selected)}
              span={timeline.shots.find((s) => s.id === selected.id)}
              sourceSeconds={selected.takes.find((x) => x.id === selected.activeTake)?.measuredSeconds ?? null}
              playheadS={player.timeS}
              disabled={busy}
              op={story.op}
              onRemoved={() => setSelectedId(null)}
            />
          ) : (
            <p className="muted-text">
              {playheadShot
                ? t("editor.selectHint", { defaultValue: "Click a clip below to trim it, split it or change how it comes in." })
                : t("editor.noClips", { defaultValue: "Add a video or picture to start the film." })}
            </p>
          )}
        </aside>
      </div>
      {notes}
      <ClipStrip
        project={project}
        timeline={timeline}
        selectedId={selectedId}
        disabled={busy}
        urlOf={(rel) => player.urlOf(copies?.[rel]?.state === "ready" && copies[rel].proxy ? (copies[rel].proxy as string) : rel)}
        onSelect={select}
        onReorder={(order) => void story.op("reorder", { order })}
        onAdd={() => void pick()}
      />
      <div className="editor__music">
        <h3 className="eyebrow">{t("editor.music.title", { defaultValue: "Music" })}</h3>
        <MusicPanel project={project} disabled={busy} op={story.op} />
        <button type="button" className="secondary-button small-button editor__more" onClick={() => onTab("timeline")}>
          {t("editor.moreSound", { defaultValue: "More sound controls on the Timeline" })}
        </button>
      </div>
      <FinishPanel story={story} project={project} timeline={timeline} render={render} dataDirectory={dataDirectory} />
      {input}
    </div>
  );
}
