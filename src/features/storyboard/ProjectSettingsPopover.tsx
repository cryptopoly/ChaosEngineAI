/**
 * "Project settings" in the project's header (D0178): the popover holds the name (rename) and a link, "Film settings
 * on Overview", which opens Overview. Overview is the one place to edit the film's size, shape, frame rate and models
 * (D0230, D0290 / STUDIO-6), so none of them is repeated here; the button's title still says the format.
 *
 * Keyboard: the button toggles it; Escape closes it and returns focus to the button (Escape in a name with unsaved
 * typing puts the name back first); a click outside closes it after the name field has saved.
 */
import { useEffect, useId, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import type { StoryboardProject } from "../../types";
import { resolutionText } from "./formatLogic";
import type { SaveResult } from "./unsavedText";
import { useUnsavedText } from "./useUnsavedText";
import "./projectNav.css";

export interface ProjectSettingsPopoverProps {
  project: StoryboardProject;
  busy: boolean;
  /** Saves the name; a promise of whether it landed keeps a refused name for "Put it back" (S-O). */
  onRename: (name: string) => SaveResult;
  /** Opens Overview, the one place for the film's settings. */
  onOpenSettings: () => void;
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
    saved: name,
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
  project, busy, onRename, onOpenSettings, defaultOpen = false,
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
          {project.editor ? null : (
            <button
              type="button"
              className="link-button project-settings__overview"
              onClick={() => {
                setOpen(false);
                onOpenSettings();
              }}
            >
              {t("projectShell.settings.onOverview", { defaultValue: "Film settings on Overview" })}
            </button>
          )}
        </div>
      ) : null}
    </div>
  );
}
