/**
 * "Project settings" in the project's header (D0178): the format chips and the name moved here, so the header keeps
 * one navigation row. The popover holds the name (rename), the aspect ratio, resolution and frame rate with their
 * fit hints, and a line with the models and voice that opens the full Project settings on Overview.
 *
 * Keyboard: the button toggles it; Escape closes it and returns focus to the button (Escape in a name with unsaved
 * typing puts the name back first); a click outside closes it after the name field has saved.
 */
import { useEffect, useId, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import type { StoryboardProject } from "../../types";
import { FormatFields } from "./FormatFields";
import { fitContext, formatPatch, resolutionText, type VideoFitSource } from "./formatLogic";
import type { ModelChoice } from "./ProjectDefaultsPanel";
import type { RunOp } from "./useStoryboard";
import type { SaveResult } from "./unsavedText";
import { useUnsavedText } from "./useUnsavedText";
import { voiceDisplayName } from "./VoicePicker";
import "./projectNav.css";

export interface ProjectSettingsPopoverProps {
  project: StoryboardProject;
  busy: boolean;
  op: RunOp;
  /** Saves the name; a promise of whether it landed keeps a refused name for "Put it back" (S-O). */
  onRename: (name: string) => SaveResult;
  /** Opens Overview with Project settings expanded (models and voice). */
  onOpenSettings: () => void;
  imageModels?: ModelChoice[];
  videoModels?: ModelChoice[];
  videoFit?: VideoFitSource;
  /** Starts open (tests). */
  defaultOpen?: boolean;
}

function GearIcon() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <circle cx="12" cy="12" r="3" />
      <path d="M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z" />
    </svg>
  );
}

/** The name, saved on blur or Enter like the header's old rename field. */
function NameField({ name, disabled, onRename }: { name: string; disabled: boolean; onRename: (name: string) => SaveResult }) {
  const { t } = useTranslation("studio");
  const [value, setValue] = useState(name);
  const [editing, setEditing] = useState(false);
  const unsaved = useUnsavedText("project:name", {
    text: value,
    dirty: editing && value.trim() !== name,
    send: (text) => onRename(text),
    restore: setValue,
  });
  useEffect(() => {
    if (!editing) setValue(name);
  }, [name, editing]);

  function commit() {
    setEditing(false);
    const trimmed = value.trim();
    if (trimmed && trimmed !== name) unsaved.save(trimmed);
    else setValue(name);
  }

  return (
    <>
      <label className="control-stack">
        <span className="eyebrow">{t("projectShell.nameLabel", { defaultValue: "Project name" })}</span>
        <input
          className="text-input"
          value={value}
          maxLength={200}
          disabled={disabled}
          onFocus={() => setEditing(true)}
          onChange={(event) => setValue(event.target.value)}
          onBlur={commit}
          onKeyDown={(event) => {
            if (event.key === "Enter") commit();
            if (event.key === "Escape" && value.trim() !== name) {
              // The first Escape puts the name back; the next one closes the popover.
              event.stopPropagation();
              setValue(name);
            }
          }}
        />
      </label>
      {unsaved.notice}
    </>
  );
}

export function ProjectSettingsPopover({
  project, busy, op, onRename, onOpenSettings, imageModels = [], videoModels = [], videoFit, defaultOpen = false,
}: ProjectSettingsPopoverProps) {
  const { t } = useTranslation("studio");
  const [open, setOpen] = useState(defaultOpen);
  const root = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const popoverId = useId();
  const d = project.defaults;

  useEffect(() => {
    if (!open) return;
    // After the focus has moved, so the name field's blur saves before the popover goes.
    const onPointer = (event: MouseEvent) => {
      if (root.current && !root.current.contains(event.target as Node)) window.setTimeout(() => setOpen(false), 0);
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      setOpen(false);
      trigger.current?.focus();
    };
    document.addEventListener("mousedown", onPointer);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onPointer);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  const nameOf = (choices: ModelChoice[], id: string | null) =>
    id ? (choices.find((c) => c.id === id)?.name ?? id) : t("board.defaults.automaticName", { defaultValue: "Automatic" });
  const format = `${d.exportPreset} · ${resolutionText(d)} · ${d.fps} fps`;

  return (
    <div className="project-settings" ref={root}>
      <button
        type="button"
        ref={trigger}
        className="secondary-button project-settings__button"
        aria-expanded={open}
        aria-controls={open ? popoverId : undefined}
        title={format}
        onClick={() => setOpen((value) => !value)}
      >
        <GearIcon />
        <span className="project-settings__label">{t("projectShell.formatTitle", { defaultValue: "Project settings" })}</span>
      </button>
      {open ? (
        <div id={popoverId} className="project-settings__popover" role="dialog" aria-label={t("projectShell.formatTitle", { defaultValue: "Project settings" })}>
          <NameField name={project.name} disabled={busy} onRename={onRename} />
          <FormatFields
            aspect={d.exportPreset}
            resolution={d.resolution}
            fps={d.fps}
            disabled={busy}
            fit={fitContext(videoFit, d.videoModel)}
            onAspect={(aspect) => void op("edit_project", formatPatch(d, { aspect }))}
            onResolution={(resolution) => void op("edit_project", formatPatch(d, { resolution }))}
            onFps={(fps) => void op("edit_project", { defaults: { fps } })}
          />
          <div className="project-settings__models">
            <span className="muted-text">
              {t("projectShell.settings.models", {
                defaultValue: "Image model {imageModel} · video model {videoModel} · voice {voice}",
                imageModel: nameOf(imageModels, d.imageModel),
                videoModel: nameOf(videoModels, d.videoModel),
                voice: d.voice ? voiceDisplayName(d.voice) : t("board.defaults.noVoice", { defaultValue: "none" }),
              })}
            </span>
            <button
              type="button"
              className="secondary-button"
              onClick={() => {
                setOpen(false);
                onOpenSettings();
              }}
            >
              {t("projectShell.settings.openAll", { defaultValue: "Change models and voice" })}
            </button>
          </div>
        </div>
      ) : null}
    </div>
  );
}
