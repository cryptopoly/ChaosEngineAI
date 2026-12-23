/**
 * One text field of the open project (the brief, a shot's words, a character's look) that saves itself (ST-11). What
 * happens to the words is in `typedWords.ts`; here is what the field needs: its text, its handlers and the note under
 * it. The words are also saved when the page is hidden, and leave with it when it closes.
 */
import { createElement, useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore, type ChangeEvent, type ReactNode } from "react";
import { apiFetch } from "../../../api";
import { createTypedWords, type FieldOptions, type TextOp } from "../typedWords";
import type { StoryboardProject } from "../../../types";
import type { UseStoryboardResult } from "../useStoryboard";
import { UnsavedTextNotice } from "../useUnsavedText";
import { OtherTextNotice } from "./OtherTextNotice";

export type { TextOp } from "../typedWords";

export interface TypedTextOptions extends FieldOptions {
  story: UseStoryboardResult;
  /** Which text of the project this is (`fieldText` in `typedWords.ts`). */
  id: string;
  /** The text the project holds now. */
  value: string;
  /** How the note shows a text of this field, when it is more than words. */
  show?: (text: string) => string;
}

export interface TypedText {
  text: string;
  /** The text that changed elsewhere, or that the words are not saved yet; null when neither. */
  notice: ReactNode;
  /** Save now what is in the field. The project with it, or null when it did not get through. */
  save: () => Promise<StoryboardProject | null>;
  /** The person changed the text in the field to this. */
  type: (text: string) => void;
  /** Put this text in the field and save it. */
  put: (text: string) => void;
  field: {
    /** Keeps the cursor by the same words when a newer text comes in under it. */
    ref: (el: HTMLInputElement | HTMLTextAreaElement | null) => void;
    value: string;
    onChange: (event: ChangeEvent<HTMLInputElement | HTMLTextAreaElement>) => void;
    onBlur: () => void;
    onCompositionStart: () => void;
    onCompositionEnd: () => void;
  };
}

/**
 * Sends an edit as the page closes: `keepalive` lets the request outlive the page where the browser allows it. A
 * browser drops one that needs a cross-origin check first; those words are in the storage and saved at the next open.
 */
function sendOnClose(story: UseStoryboardResult, [op, args]: TextOp): void {
  if (!story.projectId || !story.project) return;
  const after = () => void story.reload().then(() => story.typed?.retry()); // only a page that stayed after all
  void apiFetch(`/api/storyboard/projects/${encodeURIComponent(story.projectId)}/ops`, {
    method: "POST",
    keepalive: true,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ revision: story.project.revision, op, args }),
  }).then(after, () => undefined);
}

/** Where a place in one text is in the next: the same, or as far from the end when what changed is before it. */
function placeIn(at: number, before: string, after: string): number {
  return after.startsWith(before.slice(0, at)) ? at : Math.max(0, after.length - (before.length - at));
}

export function useTypedText({ story, id, value, op, clean, onPause, show }: TypedTextOptions): TypedText {
  // A field outside a project's page (a test) keeps its own words and saves nothing.
  const [own] = useState(() => createTypedWords({ projectId: "", send: async () => null, failure: () => ({ kind: null, reason: null }), read: async () => null }));
  const words = story.typed ?? own;
  const read = () => words.read(id);
  const state = useSyncExternalStore(words.subscribe, read, read);
  const text = state?.text ?? value;

  // As it draws, not after: a letter typed in between would find no field and be dropped.
  useLayoutEffect(() => words.attach(id, value, { op, clean, onPause }));
  // The field goes away with words in it (no blur comes then): they are saved, not left behind.
  useEffect(() => () => words.leave(id), [words, id]);

  // Listens only while the field holds words the project does not.
  const latest = useRef(story);
  latest.current = story;
  const unlanded = text !== value;
  useEffect(() => {
    if (!unlanded) return;
    const hidden = () => void (document.visibilityState === "hidden" && words.save(id));
    const closing = () => words.closing(id, (edit) => sendOnClose(latest.current, edit));
    document.addEventListener("visibilitychange", hidden);
    window.addEventListener("pagehide", closing);
    return () => {
      document.removeEventListener("visibilitychange", hidden);
      window.removeEventListener("pagehide", closing);
    };
  }, [unlanded, words, id]);

  // The browser puts the cursor at the end of a value it is given; where it was is read before, and set again after.
  const box = useRef<HTMLInputElement | HTMLTextAreaElement | null>(null);
  const el = box.current;
  const cursor = el && document.activeElement === el ? { text: el.value, from: el.selectionStart ?? 0, to: el.selectionEnd ?? 0 } : null;
  const ref = (next: HTMLInputElement | HTMLTextAreaElement | null) => {
    box.current = next ?? box.current;
    if (next && next === el && cursor && next.value !== cursor.text) {
      next.setSelectionRange(placeIn(cursor.from, cursor.text, next.value), placeIn(cursor.to, cursor.text, next.value));
    }
  };

  const shown = (one: string) => show?.(one) ?? one;
  const old = state?.old ?? null;
  const discard = () => words.discard(id);
  return {
    text,
    notice: state?.failed
      ? createElement(UnsavedTextNotice, { entry: { text: shown(text), kind: "failed", reason: state.reason ?? undefined }, onPutBack: words.retry, onDismiss: discard })
      : old !== null
        ? createElement(UnsavedTextNotice, { entry: { text: shown(old), kind: "changed" }, now: shown(text), onPutBack: () => words.put(id, old), onDismiss: discard })
      : state?.theirs.length
        ? createElement(OtherTextNotice, { texts: state.theirs, show, onUse: (other) => words.put(id, other), onKeepMine: () => words.keepMine(id) })
        : null,
    save: () => words.save(id),
    type: (next) => words.type(id, next),
    put: (next) => words.put(id, next),
    field: {
      ref,
      value: text,
      onChange: (event) => words.type(id, event.target.value),
      onBlur: () => words.leave(id),
      onCompositionStart: () => words.compose(id, true),
      onCompositionEnd: () => words.compose(id, false),
    },
  };
}
