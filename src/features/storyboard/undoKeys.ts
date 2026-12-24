/**
 * Undo and Redo in a project (STUDIO-14): what the next Undo or Redo would change, in words for the buttons' tooltips
 * ("Undo: remove a shot"), and which key presses are a project's Undo or Redo. Cmd/Ctrl+Z undoes, Shift+Cmd/Ctrl+Z
 * and Ctrl+Y redo; never while a text field (or an input method) has the keys, and never inside a dialog.
 */
import type { TFunction } from "i18next";

type StudioT = TFunction<"studio">;

/** The change an op makes, as a short phrase; null for an op without one (the tooltip then says "the last change"). */
export function opPhrase(t: StudioT, op: string | null | undefined): string | null {
  switch (op) {
    case "add_shot": return t("history.op.addShot", { defaultValue: "add a shot" });
    case "edit_shot": return t("history.op.editShot", { defaultValue: "edit a shot" });
    case "remove_shot": return t("history.op.removeShot", { defaultValue: "remove a shot" });
    case "extend_shot": return t("history.op.extendShot", { defaultValue: "extend a shot" });
    case "reorder": return t("history.op.reorder", { defaultValue: "change the shot order" });
    case "lock": return t("history.op.lock", { defaultValue: "lock or unlock a shot" });
    case "set_lengths": return t("history.op.setLengths", { defaultValue: "change the shot lengths" });
    case "set_shot_cast": return t("history.op.setShotCast", { defaultValue: "change who is in a shot" });
    case "apply_plan": return t("history.op.applyPlan", { defaultValue: "write the shots" });
    case "pick_take": return t("history.op.pickTake", { defaultValue: "pick a take" });
    case "remove_takes": return t("history.op.removeTakes", { defaultValue: "discard takes" });
    case "import_take": return t("history.op.importTake", { defaultValue: "import footage" });
    case "set_end_image": return t("history.op.setEndImage", { defaultValue: "change an end frame" });
    case "clear_vocals":
    case "set_vocal_clip": return t("history.op.setVocalClip", { defaultValue: "change a vocal" });
    case "edit_project": return t("history.op.editProject", { defaultValue: "change the film's settings" });
    case "add_reference":
    case "add_characters": return t("history.op.addReference", { defaultValue: "add to the cast" });
    case "edit_reference": return t("history.op.editReference", { defaultValue: "edit the cast" });
    case "remove_reference": return t("history.op.removeReference", { defaultValue: "remove from the cast" });
    case "add_audio": return t("history.op.addAudio", { defaultValue: "add a sound" });
    case "edit_audio": return t("history.op.editAudio", { defaultValue: "change a sound" });
    case "remove_audio": return t("history.op.removeAudio", { defaultValue: "remove a sound" });
    case "set_captions":
    case "add_caption":
    case "edit_caption":
    case "remove_caption": return t("history.op.captions", { defaultValue: "change the captions" });
    default: return null;
  }
}

/** The Undo button's tooltip. */
export function undoTitle(t: StudioT, op: string | null | undefined): string {
  const what = opPhrase(t, op);
  return what
    ? t("history.undoWhat", { defaultValue: "Undo: {what}", what })
    : t("history.undoLast", { defaultValue: "Undo the last change" });
}

/** The Redo button's tooltip. */
export function redoTitle(t: StudioT, op: string | null | undefined): string {
  const what = opPhrase(t, op);
  return what
    ? t("history.redoWhat", { defaultValue: "Redo: {what}", what })
    : t("history.redoLast", { defaultValue: "Redo the last undone change" });
}

/** A target that takes typed text: there Cmd/Ctrl+Z is the field's own undo. */
const NOT_TEXT_INPUTS = new Set(["checkbox", "radio", "range", "button", "submit", "reset", "color", "file", "image"]);

export function takesText(target: EventTarget | null): boolean {
  if (!target || typeof (target as Element).closest !== "function") return false;
  const el = target as HTMLElement;
  if (el.isContentEditable) return true;
  const tag = el.tagName;
  if (tag === "TEXTAREA" || tag === "SELECT") return true;
  if (tag === "INPUT") return !NOT_TEXT_INPUTS.has(((el as HTMLInputElement).type || "text").toLowerCase());
  return false;
}

export interface UndoKeyInput {
  key: string;
  meta: boolean;
  ctrl: boolean;
  shift: boolean;
  alt: boolean;
  /** An input method is composing (`event.isComposing`, or key "Process"). */
  composing: boolean;
  target: EventTarget | null;
  /** Something else already handled the key (the Timeline's mixer does its own Undo). */
  handled: boolean;
}

/** "undo", "redo" or null: what a key press means for the open project. */
export function undoKeyAction(input: UndoKeyInput): "undo" | "redo" | null {
  if (input.handled || input.composing || input.key === "Process" || input.alt) return null;
  if (!(input.meta || input.ctrl)) return null;
  if (takesText(input.target)) return null;
  const target = input.target as Element | null;
  if (target && typeof target.closest === "function" && target.closest(".modal-overlay, [role='dialog'], dialog")) return null;
  const key = input.key.length === 1 ? input.key.toLowerCase() : input.key;
  if (key === "z") return input.shift ? "redo" : "undo";
  if (key === "y" && input.ctrl && !input.meta) return "redo";
  return null;
}
