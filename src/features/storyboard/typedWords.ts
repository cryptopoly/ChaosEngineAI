/**
 * Words typed into the open project's text fields (the name, the brief, a shot's words and spoken lines, the style's and
 * the cast's, the end title),
 * from the first key until the project holds them (ST-11). They live with the project (`useStoryboard`), not with the
 * field, so a step that closes does not end a save. The rules:
 * - What a person types stays in the field and is saved, two seconds after the typing stops or when the field is left.
 * - Text that changed elsewhere meanwhile (another window, the lead) waits beside the field until the person takes it,
 *   keeps their own or leaves the project. Their words are saved on top of it, so Undo reaches both.
 * - A save refused because something else in the project changed is sent again by itself, with growing pauses, and so
 *   is one the backend did not answer.
 * - Words on their way are also in this browser's storage until they land, so a reload, a closed window or a backend
 *   that is away does not lose them: they are saved when the project is next open.
 */
import type { StoryboardOpArgs, StoryboardOpName, StoryboardProject } from "../../types";

export const SAVE_PAUSE_MS = 2000;
/** The pauses before a refused or unanswered save is sent again; after the last one it waits for the next key, step or reconnect. */
export const RETRY_MS = [100, 500, 1500, 4000, 10000];
const STORAGE_KEY = "chaosengine.studio.typedWords";

export type TextOp = { [K in StoryboardOpName]: [name: K, args: StoryboardOpArgs[K]] }[StoryboardOpName];

export interface FieldOptions {
  /** The edit that saves `text`, when it does more than set the text (`fieldEdit`). */
  op?: (text: string) => TextOp;
  /** What of the typing is saved; null when it cannot be (an empty name), and leaving the field puts the saved text back. */
  clean?: (text: string) => string | null;
  /** False: no save on a pause, only when the field is left or the page goes. */
  onPause?: boolean;
}

/** What a field shows when that is not simply the project's text. */
export interface FieldState {
  text: string;
  /** Texts others wrote here while the person was typing, the newest first. */
  theirs: readonly string[];
  /** The last try did not get through; the words are kept and sent again. */
  failed: boolean;
}

interface Words {
  text: string;
  /** Sent even when newer words follow, so Undo has them. */
  pinned?: boolean;
}

interface Field {
  options: FieldOptions | null;
  /** The project's text on screen (`value`), and the newest one known here (`base`). */
  value: string;
  base: string;
  text: string;
  theirs: string[];
  failed: boolean;
  /** The person typed since the cursor came into the field. */
  typing: boolean;
  composing: boolean;
  timer?: ReturnType<typeof setTimeout>;
  /** Not in the project yet, the oldest first. */
  outbox: Words[];
  sending: boolean;
  running: boolean;
  wake?: () => void;
  /** Who waits for the outbox to empty (`save`). */
  waiting: Array<(project: StoryboardProject | null) => void>;
  state: FieldState | null;
}

/** A shot's spoken line as one text: who says it (a cast id, empty for the narrator) and the words; "" is no line. */
export const lineText = (speaker: string | null | undefined, words: string) => `${speaker ?? ""}\n${words}`;

export function lineParts(text: string): { speaker: string; words: string } {
  const at = text.indexOf("\n");
  return { speaker: text.slice(0, Math.max(at, 0)), words: text.slice(at + 1) };
}

/** An id for a line added here; a later one sorts after it. */
export const newLineId = () => `new_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;

/** `lines` with one more: the last, but before those added after it, since a save that is sent again lands late. */
export function withLine<T extends { id: string }>(lines: readonly T[], line: T): T[] {
  const later = lines.findIndex((other) => other.id.startsWith("new_") && other.id > line.id);
  const at = later < 0 ? lines.length : later;
  return [...lines.slice(0, at), line, ...lines.slice(at)];
}

/**
 * The text a field's id stands for, or null when its shot or reference is gone. The ids: "overview:name",
 * "overview:brief", "style:words" (the film's style, which may not be there yet), "export:endText",
 * "shots:<shot>:<key>", "refs:<reference>:<key>" and "lines:<shot>:<line>" (`lineText`; the line may not be there yet).
 */
export function fieldText(project: StoryboardProject, id: string): string | null {
  if (id === "overview:name") return project.name;
  if (id === "overview:brief") return project.plan?.brief ?? "";
  if (id === "style:words") return project.references.styles?.[0]?.description ?? "";
  if (id === "export:endText") return project.export.endText ?? "";
  const [kind, owner, key] = id.split(":");
  if (kind === "lines") {
    const shot = project.shots.find((item) => item.id === owner);
    const line = shot?.lines?.find((item) => item.id === key);
    return line ? lineText(line.speaker, line.text) : shot ? "" : null;
  }
  const all: Array<{ id: string }> = kind === "shots"
    ? project.shots
    : [...project.references.characters, ...(project.references.places ?? []), ...(project.references.styles ?? [])];
  const found = all.find((item) => item.id === owner) as Record<string, unknown> | undefined;
  return found ? String(found[key] ?? "") : null;
}

/** The edit that gives the field with this id this text. */
export function fieldEdit(project: StoryboardProject, id: string, text: string): TextOp {
  if (id === "overview:name") return ["edit_project", { name: text }];
  if (id === "overview:brief") return ["set_plan", { brief: text }];
  if (id === "style:words") {
    const style = project.references.styles?.[0];
    return style
      ? ["edit_reference", { refId: style.id, description: text }]
      : ["add_reference", { kind: "style", name: "", description: text }];
  }
  if (id === "export:endText") return ["edit_project", { export: { endText: text } }];
  const [kind, owner, key] = id.split(":");
  if (kind === "lines") {
    // The op takes the whole list: the shot's other lines go in it as they are now.
    const now = (project.shots.find((item) => item.id === owner)?.lines ?? []).map((line) => ({ id: line.id, speaker: line.speaker ?? null, text: line.text }));
    const { speaker, words } = lineParts(text);
    const line = { id: key, speaker: project.references.characters.some((ref) => ref.id === speaker) ? speaker : null, text: words };
    const lines = !words
      ? now.filter((other) => other.id !== key)
      : now.some((other) => other.id === key)
        ? now.map((other) => (other.id === key ? line : other))
        : withLine(now, line);
    return ["set_lines", { shotId: owner, lines }];
  }
  return kind === "shots" ? ["edit_shot", { shotId: owner, [key]: text }] : ["edit_reference", { refId: owner, [key]: text }];
}

/** Per project and field: the words, and the project's text they were typed over. */
type Kept = Record<string, Record<string, { text: string; base: string }>>;

function readKept(): Kept {
  try {
    return (JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "{}") as Kept) ?? {};
  } catch {
    return {}; // no storage here, or not ours to read
  }
}

function writeKept(kept: Kept): void {
  try {
    if (Object.keys(kept).length > 0) localStorage.setItem(STORAGE_KEY, JSON.stringify(kept));
    else localStorage.removeItem(STORAGE_KEY);
  } catch {
    // Full or switched off: the words are still in the field and on their way.
  }
}

export interface TypedWordsDeps {
  projectId: string;
  /**
   * Sends what `build` makes of the newest project, in turn with the project's other changes; nothing when it makes
   * null. The project with the edit in it, or null when it did not land; after a refusal the server's project was read.
   */
  send: (build: (project: StoryboardProject) => TextOp | null) => Promise<StoryboardProject | null>;
  /** Whether the last `send` was refused as a stale revision, and so the backend is there. */
  wasStale: () => boolean;
}

export type TypedWords = ReturnType<typeof createTypedWords>;

export function createTypedWords({ projectId, send, wasStale }: TypedWordsDeps) {
  const fields = new Map<string, Field>();
  const listeners = new Set<() => void>();
  let project: StoryboardProject | null = null; // the newest one seen

  const wanted = (f: Field) => (f.options?.clean ? f.options.clean(f.text) : f.text);
  const newest = (f: Field): Words | undefined => f.outbox[f.outbox.length - 1];
  const last = (f: Field) => newest(f)?.text ?? f.base;
  const dirty = (f: Field) => {
    const next = wanted(f);
    return next !== null && next !== last(f);
  };

  function changed() {
    for (const f of fields.values()) {
      const plain = f.text === f.value && f.theirs.length === 0 && !f.failed;
      const now = f.state;
      if (plain) f.state = null;
      else if (!now || now.text !== f.text || now.theirs !== f.theirs || now.failed !== f.failed) {
        f.state = { text: f.text, theirs: f.theirs, failed: f.failed };
      }
    }
    for (const listener of Array.from(listeners)) listener();
  }

  /** Keep a field's unsaved words in the browser's storage, or take them out once they landed. */
  function keep(id: string, f: Field) {
    const kept = readKept();
    const words = newest(f);
    const mine = { ...kept[projectId] };
    if (words) mine[id] = { text: words.text, base: f.base };
    else if (id in mine) delete mine[id];
    else return;
    if (Object.keys(mine).length > 0) kept[projectId] = mine;
    else delete kept[projectId];
    writeKept(kept);
  }

  /** The project was read: which fields' text changed elsewhere, and what that means for each. */
  function see(next: StoryboardProject) {
    if (project && next.revision < project.revision) return;
    const opened = project === null;
    project = next;
    for (const [id, f] of fields) {
      const now = fieldText(next, id);
      if (now === null) continue;
      if (now === f.base) {
        if (f.outbox.length > 0 && !f.failed) void run(id, f); // its shot is back
        continue;
      }
      const mine = f.typing || f.outbox.length > 0 || dirty(f);
      const own = f.outbox.some((words) => words.text === now);
      f.base = now;
      if (!mine) f.text = now;
      else if (!own && wanted(f) !== null && wanted(f) !== now) {
        f.theirs = [now, ...f.theirs.filter((text) => text !== now)];
        if (f.typing) pause(id, f);
      }
    }
    if (opened) unkeep(next);
    changed();
  }

  /** Words a page that is gone left in the storage: back in their field, and saved. */
  function unkeep(opened: StoryboardProject) {
    for (const [id, words] of Object.entries(readKept()[projectId] ?? {})) {
      const now = fieldText(opened, id);
      const f = fields.get(id) ?? add(id, now ?? "");
      if (now === null || now === words.text) {
        keep(id, f); // its shot is gone, or the words landed after all: out of the storage
        continue;
      }
      f.text = words.text;
      f.outbox = [{ text: words.text }];
      if (now !== words.base) f.theirs = [now];
      void run(id, f);
    }
  }

  function add(id: string, value: string): Field {
    const f: Field = {
      options: null, value, base: value, text: value, theirs: [], failed: false, typing: false, composing: false,
      outbox: [], sending: false, running: false, waiting: [], state: null,
    };
    fields.set(id, f);
    return f;
  }

  /** Put what is in the field in line to be saved; it takes the place of older words that were not sent yet. */
  function line(f: Field, pinned = false) {
    const next = wanted(f);
    if (next !== null && next !== last(f)) {
      while (f.outbox.length > (f.sending ? 1 : 0) && !newest(f)?.pinned) f.outbox.pop();
      if (next !== last(f)) f.outbox.push({ text: next });
    }
    const words = newest(f);
    if (pinned && words) words.pinned = true;
  }

  const edit = (at: StoryboardProject, id: string, f: Field, words: Words) => f.options?.op?.(words.text) ?? fieldEdit(at, id, words.text);

  function answer(f: Field, saved: StoryboardProject | null) {
    for (const done of f.waiting.splice(0)) done(saved);
  }

  async function run(id: string, f: Field): Promise<void> {
    if (f.running) return;
    f.running = true;
    let tries = 0;
    while (f.outbox.length > 0) {
      const words = f.outbox[0];
      let there = false;
      let gone = false;
      keep(id, f);
      f.sending = true;
      const landed = await send((at) => {
        see(at);
        const now = fieldText(at, id);
        gone = now === null;
        there = now === words.text;
        return gone || there ? null : edit(at, id, f, words);
      }).catch(() => null);
      f.sending = false;
      if (landed || there) {
        if (f.outbox.length === 1) answer(f, landed ?? project);
        f.outbox.shift();
        f.base = words.text;
        f.failed = false;
        tries = 0;
        keep(id, f);
        changed();
        continue;
      }
      if (gone) break; // its shot was removed; an Undo brings the field back, and the words with it
      const tryAgain = tries < RETRY_MS.length;
      if (!tryAgain || !wasStale()) {
        f.failed = true;
        answer(f, null);
      }
      changed();
      if (!tryAgain) break;
      await new Promise<void>((resolve) => {
        const timer = setTimeout(resolve, RETRY_MS[tries]);
        f.wake = () => {
          clearTimeout(timer);
          resolve();
        };
      });
      f.wake = undefined;
      tries += 1;
    }
    f.running = false;
    answer(f, null);
  }

  function flush(id: string, f: Field) {
    clearTimeout(f.timer);
    line(f);
    keep(id, f);
    if (f.outbox.length > 0) void run(id, f);
  }

  function pause(id: string, f: Field) {
    clearTimeout(f.timer);
    if (f.options?.onPause === false || f.composing) return;
    f.timer = setTimeout(() => flush(id, f), SAVE_PAUSE_MS);
  }

  const on = (id: string, change: (f: Field) => void) => {
    const f = fields.get(id);
    if (!f) return;
    change(f);
    changed();
  };

  return {
    subscribe(listener: () => void) {
      listeners.add(listener);
      return () => void listeners.delete(listener);
    },
    /** What the field shows when that is not simply the project's text; else null. */
    read: (id: string): FieldState | null => fields.get(id)?.state ?? null,
    /** The fields whose id starts so and that show something else than the project's text: [rest of the id, text], as JSON. */
    unsaved: (start: string): string => JSON.stringify(Array.from(fields)
      .filter(([id, f]) => id.startsWith(start) && (f.text !== f.base || f.theirs.length > 0))
      .map(([id, f]) => [id.slice(start.length), f.text])),
    /** The field is on screen with the project's text `value`; called as it draws. */
    attach(id: string, value: string, options: FieldOptions) {
      const f = fields.get(id) ?? add(id, value);
      f.value = value;
      f.options = options;
    },
    type: (id: string, text: string) => on(id, (f) => {
      f.text = text;
      f.typing = true;
      pause(id, f);
    }),
    /** An input method started or finished a word: it is not saved half way. */
    compose: (id: string, composing: boolean) => on(id, (f) => {
      f.composing = composing;
      pause(id, f);
    }),
    /** Save now what is in the field. The project with it, or null when it did not get through. */
    save(id: string): Promise<StoryboardProject | null> {
      on(id, (f) => {
        flush(id, f);
        f.wake?.();
      });
      const f = fields.get(id);
      return f?.outbox.length ? new Promise((resolve) => f.waiting.push(resolve)) : Promise.resolve(project);
    },
    /** The cursor left the field, or the field left the screen. */
    leave: (id: string) => on(id, (f) => {
      f.typing = false;
      f.composing = false;
      flush(id, f);
      f.text = last(f);
    }),
    /** Take this text instead of what is in the field; what was there is saved first, so Undo has it. */
    put: (id: string, text: string) => on(id, (f) => {
      line(f, true);
      f.text = text;
      f.theirs = [];
      flush(id, f);
    }),
    keepMine: (id: string) => on(id, (f) => {
      f.theirs = [];
    }),
    /** Give up words that could not be saved: the field shows the project's text. */
    discard: (id: string) => on(id, (f) => {
      f.outbox = f.sending ? f.outbox.slice(0, 1) : [];
      f.text = last(f);
      f.failed = false;
      keep(id, f);
    }),
    /** Send again what is still waiting (the backend is back, or the person asked). */
    retry() {
      for (const [id, f] of fields) {
        f.wake?.();
        if (f.outbox.length > 0) void run(id, f);
      }
    },
    see,
    /** The page is going: the words go in the storage, and to `post` for a last request. */
    closing: (id: string, post: (op: TextOp) => void) => on(id, (f) => {
      clearTimeout(f.timer);
      line(f);
      keep(id, f);
      const words = newest(f);
      if (words && project) post(edit(project, id, f, words));
    }),
  };
}
