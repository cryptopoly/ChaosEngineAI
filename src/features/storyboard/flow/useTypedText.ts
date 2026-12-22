/**
 * One text field of the open project (the brief, a shot's words, a character's look) that saves itself (ST-11). What
 * happens to the words is in `typedWords.ts`; here is what the field needs: its text, its handlers and the note under
 * it. The words are also saved when the page is hidden, and leave with it when it closes.
 */
import { createElement, useEffect, useRef, useState, useSyncExternalStore, type ChangeEvent, type ReactNode } from "react";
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

export function useTypedText({ story, id, value, op, clean, onPause, show }: TypedTextOptions): TypedText {
  // A field outside a project's page (a test) keeps its own words and saves nothing.
  const [own] = useState(() => createTypedWords({ projectId: "", send: async () => null, wasStale: () => false }));
  const words = story.typed ?? own;
  const read = () => words.read(id);
  const state = useSyncExternalStore(words.subscribe, read, read);
  const text = state?.text ?? value;

  useEffect(() => words.attach(id, value, { op, clean, onPause }));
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

  return {
    text,
    notice: state?.failed
      ? createElement(UnsavedTextNotice, { entry: { text: show?.(text) ?? text, kind: "failed" }, onPutBack: words.retry, onDismiss: () => words.discard(id) })
      : state?.theirs.length
        ? createElement(OtherTextNotice, { texts: state.theirs, show, onUse: (other) => words.put(id, other), onKeepMine: () => words.keepMine(id) })
        : null,
    save: () => words.save(id),
    type: (next) => words.type(id, next),
    put: (next) => words.put(id, next),
    field: {
      value: text,
      onChange: (event) => words.type(id, event.target.value),
      onBlur: () => words.leave(id),
      onCompositionStart: () => words.compose(id, true),
      onCompositionEnd: () => words.compose(id, false),
    },
  };
}
