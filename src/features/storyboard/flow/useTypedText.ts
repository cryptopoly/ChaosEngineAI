/**
 * One text field of the open project (the brief, a shot's words) that saves itself (ST-11): about two seconds after
 * the typing stops, when the field is left, and when the page is hidden or closed. One burst of typing is one op, so
 * one Undo step. What is in the field while someone types is never replaced: a save that lands late changes nothing
 * on screen, and text that changed elsewhere meanwhile (another window, the lead) waits until the typing stops, then
 * shows as it does after a refused save, with the typed words kept beside it (`useUnsavedText`). One save of a field
 * runs at a time, so a refused one is known before newer words are sent.
 */
import { useEffect, useRef, useState, type ChangeEvent, type ReactNode } from "react";
import { apiFetch } from "../../../api";
import type { StoryboardOpArgs, StoryboardOpName } from "../../../types";
import type { UseStoryboardResult } from "../useStoryboard";
import { useUnsavedStore, useUnsavedText } from "../useUnsavedText";

export const SAVE_PAUSE_MS = 2000;

export type TextOp = { [K in StoryboardOpName]: [name: K, args: StoryboardOpArgs[K]] }[StoryboardOpName];

export interface TypedTextOptions {
  story: UseStoryboardResult;
  /** Where refused words are kept, one key a field (`useUnsavedText`). */
  id: string;
  /** The text the project holds now. */
  value: string;
  /** The edit that saves `text`. */
  op: (text: string) => TextOp;
  /** What of the typing is saved; null when it cannot be (an empty name), and leaving the field puts the saved text back. */
  clean?: (text: string) => string | null;
  /** False: no save on a pause, only when the field is left or the page goes. */
  onPause?: boolean;
}

export interface TypedText {
  text: string;
  /** The "Your text was not saved" line, or null. */
  notice: ReactNode;
  /** Save now what is in the field. */
  save: () => void;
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
 * browser drops one that needs a cross-origin check first, so this lands when the project saved something in the last
 * ten minutes (how long the backend lets that check be remembered), as it has after any pause in the typing.
 */
function sendOnClose(story: UseStoryboardResult, [op, args]: TextOp): void {
  if (!story.projectId || !story.project) return;
  void apiFetch(`/api/storyboard/projects/${encodeURIComponent(story.projectId)}/ops`, {
    method: "POST",
    keepalive: true,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ revision: story.project.revision, op, args }),
  }).then(() => story.reload(), () => undefined); // only a page that stayed after all is still here to read it
}

export function useTypedText(options: TypedTextOptions): TypedText {
  const { id, value } = options;
  const [text, setText] = useState(value);
  const latest = useRef(options);
  latest.current = options;
  const store = useUnsavedStore();
  const now = useRef({
    text: value,
    saved: value, // the last text sent, or read from the project
    landed: null as string | null, // a save that landed but whose project was not drawn yet
    sending: 0,
    again: false, // asked to save while a save was on its way
    held: false, // the project's text changed elsewhere while someone typed here
    composing: false, // an input method's word is not finished
    timer: undefined as ReturnType<typeof setTimeout> | undefined,
  }).current;

  const wanted = () => (latest.current.clean ? latest.current.clean(now.text) : now.text);
  const dirty = () => {
    const next = wanted();
    return next !== null && next !== now.saved;
  };
  function show(next: string) {
    now.text = next;
    setText(next);
  }

  function send(next: string): Promise<boolean> {
    const { story, op } = latest.current;
    now.saved = next;
    now.sending += 1;
    const [name, args] = op(next);
    return story.op(name, args as StoryboardOpArgs[typeof name]).catch(() => false).then((ok) => {
      now.sending -= 1;
      if (ok) now.landed = next;
      const newer = dirty(); // words typed since: they are still in the field, and their own save says how it went
      if (now.again) {
        now.again = false;
        flush();
      }
      return ok || newer || latest.current.value === next;
    });
  }

  const unsaved = useUnsavedText(id, { text, dirty: dirty(), send, restore: show });

  function flush() {
    clearTimeout(now.timer);
    if (now.sending > 0) {
      now.again = true;
      return;
    }
    const next = wanted();
    if (now.held) {
      now.held = false;
      now.saved = latest.current.value;
      show(now.saved);
      if (next !== null && next !== now.saved) store.set(id, { text: next, kind: "conflict" });
      return;
    }
    if (next !== null && next !== now.saved) unsaved.save(next);
  }
  const flushNow = useRef(flush);
  flushNow.current = flush;

  function pauseThenSave() {
    clearTimeout(now.timer);
    if (latest.current.onPause === false || now.composing) return;
    now.timer = setTimeout(() => flushNow.current(), SAVE_PAUSE_MS);
  }

  // The project's text changed: our own save, or an edit from elsewhere (Undo, a Rewrite, another window).
  useEffect(() => {
    const own = value === now.landed;
    now.landed = null;
    if (value === now.saved || wanted() === value) {
      now.saved = value;
      now.held = false;
    } else if (!own && dirty()) {
      now.held = true;
    } else if (!own) {
      now.saved = value;
      show(value);
    }
  }, [value]);

  // The field goes away with words in it (no blur comes then): they are saved, not left behind.
  useEffect(() => () => flushNow.current(), []);

  // Listens only while the field holds words the project does not.
  const unlanded = text !== value;
  useEffect(() => {
    if (!unlanded) return;
    const hidden = () => document.visibilityState === "hidden" && flushNow.current();
    const closing = () => {
      const next = wanted();
      if (next === null || next === latest.current.value || now.held) return;
      clearTimeout(now.timer);
      now.saved = next;
      sendOnClose(latest.current.story, latest.current.op(next));
    };
    document.addEventListener("visibilitychange", hidden);
    window.addEventListener("pagehide", closing);
    return () => {
      document.removeEventListener("visibilitychange", hidden);
      window.removeEventListener("pagehide", closing);
    };
  }, [unlanded]);

  return {
    text,
    notice: unsaved.notice,
    save: flush,
    put: (next) => {
      show(next);
      flush();
    },
    field: {
      value: text,
      onChange: (event) => {
        show(event.target.value);
        pauseThenSave();
      },
      onBlur: () => {
        now.composing = false;
        flush();
        if (!dirty() && now.text !== now.saved) show(now.saved);
      },
      onCompositionStart: () => {
        now.composing = true;
        clearTimeout(now.timer);
      },
      onCompositionEnd: () => {
        now.composing = false;
        pauseThenSave();
      },
    },
  };
}
