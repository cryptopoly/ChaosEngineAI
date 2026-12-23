/**
 * Words typed into the open project's text fields (the name, the brief, a shot's words and spoken lines, the style's and
 * the cast's, the end title),
 * from the first key until the project holds them (ST-11). They live with the project (`useStoryboard`), not with the
 * field, so a step that closes does not end a save. The rules:
 * - What a person types stays in the field and is saved, two seconds after the typing stops or when the field is left.
 * - Text that changed elsewhere meanwhile (another window, the lead) waits beside the field until the person takes it,
 *   keeps their own or leaves the project. Their words are saved on top of it, so Undo reaches both. A field whose words
 *   are all saved simply shows the newer text.
 * - A save refused because something else in the project changed is sent again by itself, with growing pauses, and so
 *   is one the backend did not answer.
 * - Words given up are not saved: when a save of them lands after all, or landed without an answer, the text before them
 *   is put back.
 * - A project left for the list keeps its saver, and the page that opens it again goes on with it (`saverOf`): its words
 *   are in their fields at once, whatever is still on its way.
 * - Words on their way are also in this browser's storage until they land, so a reload, a closed window or a backend
 *   that is away does not lose them. When the project is next open they are saved if its text is still the one they were
 *   typed over; if not, it stays as it is and the words are offered under the field.
 */
import type { StoryboardOpArgs, StoryboardOpName, StoryboardProject } from "../../types";
import { forgetKept, keptWords, type Words } from "./keptText";
import type { UnsavedKind } from "./unsavedText";

export const SAVE_PAUSE_MS = 2000;
/** The pauses before a refused or unanswered save is sent again; after the last one it waits for the next key, step or reconnect. */
export const RETRY_MS = [100, 500, 1500, 4000, 10000];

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
  /** Words of a page that is gone, typed over a text that has changed since: offered, not saved. */
  old: string | null;
  /** The last try did not get through; the words are kept and sent again. */
  failed: boolean;
  /** Why, when the backend said so. */
  reason: string | null;
}

interface Field {
  options: FieldOptions | null;
  /** The project's text on screen (`value`), and the newest one known here (`base`). */
  value: string;
  base: string;
  text: string;
  theirs: string[];
  /** Offered (`FieldState.old`), the newest first. */
  old: string[];
  failed: boolean;
  reason: string | null;
  composing: boolean;
  timer?: ReturnType<typeof setTimeout>;
  /** Not in the project yet, the oldest first. */
  outbox: Words[];
  /** Sent since the last save that landed, over which text; one without an answer may have landed. */
  tried: Words[];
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

/** How a page of the project sends and reads. */
export interface SavesBy {
  /**
   * Sends what `build` makes of the newest project, in turn with the project's other changes; nothing when it makes
   * null. The project with the edit in it, or null when it did not land; after a refusal the server's project was read.
   */
  send: (build: (project: StoryboardProject) => TextOp | null) => Promise<StoryboardProject | null>;
  /** Why the last `send` did not land: "conflict" is a stale revision; `reason` is what the backend said. */
  failure: () => { kind: UnsavedKind | null; reason: string | null };
  /** The project as the backend has it now; null when it does not answer. The page shows it too. */
  read: () => Promise<StoryboardProject | null>;
}

export type TypedWords = ReturnType<typeof createTypedWords>;

const savers = new Map<string, TypedWords>();

/** This window's one saver of the project; `by` is the first page's. */
export function saverOf(projectId: string, by: SavesBy): TypedWords {
  const saver = savers.get(projectId) ?? createTypedWords({ projectId, ...by });
  savers.set(projectId, saver);
  return saver;
}

/** The project is deleted: nothing typed in it is sent or kept any more. */
export function forgetWords(projectId: string): void {
  savers.get(projectId)?.forget();
  savers.delete(projectId);
  forgetKept(projectId);
}

export function createTypedWords({ projectId, ...first }: SavesBy & { projectId: string }) {
  let by: SavesBy = first; // the page that is open, or was last
  const fields = new Map<string, Field>();
  const listeners = new Set<() => void>();
  const page = `#${Math.random().toString(36).slice(2, 10)}`; // each page keeps its own words, and leaves the others' alone
  const left: Array<[key: string, kept: { out?: Words[]; old?: string[] }]> = []; // by pages that are gone, the newest first
  let project: StoryboardProject | null = null; // the newest one seen

  const wanted = (f: Field) => (f.options?.clean ? f.options.clean(f.text) : f.text);
  const newest = (f: Field): Words | undefined => f.outbox[f.outbox.length - 1];
  const last = (f: Field) => newest(f)?.given ?? newest(f)?.text ?? f.base;
  /** The person's words are in the field and not in the project. */
  const unsavedIn = (f: Field) => f.outbox.length > 0 || (f.text !== f.base && wanted(f) !== f.base);

  function changed() {
    for (const f of fields.values()) {
      const { text, theirs, failed, reason } = f;
      const old = f.old[0] ?? null;
      const now = f.state;
      if (text === f.value && theirs.length === 0 && old === null && !failed) f.state = null;
      else if (!now || now.text !== text || now.theirs !== theirs || now.old !== old || now.failed !== failed || now.reason !== reason) {
        f.state = { text, theirs, old, failed, reason };
      }
    }
    for (const listener of Array.from(listeners)) listener();
  }

  /** Keep a field's unsaved words in the browser's storage, or take them out once they landed. */
  function keep(id: string, f: Field) {
    const kept = keptWords.read(projectId);
    const key = id + page;
    if (f.outbox.length > 0 || f.old.length > 0) kept[key] = { out: f.outbox, old: f.old };
    else if (key in kept) delete kept[key];
    else return;
    keptWords.write(projectId, kept);
  }

  /** The project was read, by the page `from`: which fields' text changed elsewhere, and what that means for each. */
  function see(next: StoryboardProject, from = by) {
    if (from !== by) {
      // Opened again. What a page before it saved since this was read is not in it: then it is read once more.
      const newer = project && next.revision < project.revision;
      by = from;
      project = null;
      left.length = 0;
      for (const f of fields.values()) f.theirs = [];
      if (newer) return void by.read().then(changed);
    }
    if (project && next.revision < project.revision) return;
    if (!project) left.push(...Object.entries(keptWords.read(projectId)).filter(([key]) => !key.endsWith(page)).reverse());
    project = next;
    for (const [id, f] of fields) {
      const now = fieldText(next, id);
      if (now === null) continue;
      if (f.outbox.length > 0 && !f.failed) void run(id, f); // its shot is back
      if (now === f.base) continue;
      const mine = unsavedIn(f);
      const own = [...f.outbox, ...f.tried].some((words) => words.text === now);
      const words = newest(f);
      const givenUp = !own && (words?.given !== undefined || words?.back) && f.text === last(f);
      f.base = now;
      // Newer than the words given up: they are in it no more, and the text before them is not put back over it.
      if (!own) f.outbox = f.outbox.filter((one) => one.given === undefined && !one.back);
      if (!mine || givenUp) {
        f.text = now;
        f.theirs = []; // older than this one
        answer(f, next);
      } else if (!own && wanted(f) !== null && wanted(f) !== now) {
        f.theirs = [now, ...f.theirs.filter((text) => text !== now)];
      }
    }
    for (const one of left.splice(0)) if (!unkeep(next, ...one)) left.push(one);
    changed();
  }

  /** Of words that are not sent: the newest, and those that newer ones did not replace. */
  const toOffer = (out: Words[]) => out.filter((words, i) => !words.back && (words.pinned || i === out.length - 1)).map((words) => words.text).reverse();

  /** The person goes on in the field: what is on its way is theirs. */
  const goOn = (f: Field) => f.outbox.forEach((words) => { words.left = false; });

  /**
   * Words a page that is gone left in the storage: from the first that was typed over the text there is now they are
   * saved, else they are offered. False while their shot is gone: an Undo may bring it back.
   */
  function unkeep(at: StoryboardProject, key: string, { out = [], old = [] }: { out?: Words[]; old?: string[] }): boolean {
    const id = key.slice(0, key.lastIndexOf("#"));
    const now = fieldText(at, id);
    if (now === null) return false;
    out = out.flatMap((words) => (words.given === undefined ? [words] : words.text === now ? [{ text: words.given, over: now, back: true }] : []));
    const f = fields.get(id) ?? add(id, now);
    const from = unsavedIn(f) ? -1 : out.findIndex((words) => words.over === now);
    if (from >= 0) {
      f.outbox = out.slice(from).map((words) => ({ ...words, left: true }));
      f.text = last(f);
    } else old = [...toOffer(out), ...old];
    f.old = Array.from(new Set([...f.old, ...old])).filter((text) => text !== now); // that one landed after all
    const kept = keptWords.read(projectId);
    delete kept[key];
    keptWords.write(projectId, kept);
    keep(id, f);
    if (f.outbox.length > 0) void run(id, f);
    return true;
  }

  function add(id: string, value: string): Field {
    const f: Field = {
      options: null, value, base: value, text: value, theirs: [], old: [], failed: false, reason: null, composing: false,
      outbox: [], tried: [], sending: false, running: false, waiting: [], state: null,
    };
    fields.set(id, f);
    return f;
  }

  /** Put what is in the field in line to be saved; it takes the place of older words that were not sent yet. */
  function line(f: Field, pinned = false) {
    const next = wanted(f);
    if (next !== null && f.text !== last(f) && next !== last(f)) {
      let over = last(f);
      while (f.outbox.length > (f.sending ? 1 : 0) && !newest(f)?.pinned) over = f.outbox.pop()!.over;
      if (next !== last(f)) f.outbox.push({ text: next, over });
    }
    const words = newest(f);
    if (pinned && words) words.pinned = true;
  }

  const edit = (at: StoryboardProject, id: string, f: Field, text: string) => f.options?.op?.(text) ?? fieldEdit(at, id, text);

  function answer(f: Field, saved: StoryboardProject | null) {
    for (const done of f.waiting.splice(0)) done(saved);
  }

  /** The backend's project, after words were given up: when one of their tries is in it, the text before is put back. */
  function look(id: string, f: Field, at: StoryboardProject) {
    see(at);
    const given = f.outbox.filter((words) => words.given !== undefined);
    if (given.length === 0) return; // typed over meanwhile
    const typedOn = given.length < f.outbox.length || f.text !== last(f);
    f.outbox = f.outbox.filter((words) => words.given === undefined);
    const landed = given.find((words) => words.text === f.base);
    if (!typedOn) {
      f.text = landed?.given ?? f.base;
      if (landed) f.outbox.push({ text: f.text, over: f.base, back: true });
      else answer(f, at);
    }
    keep(id, f);
    changed();
  }

  async function run(id: string, f: Field): Promise<void> {
    if (f.running) return;
    f.running = true;
    let tries = 0;
    while (f.outbox.length > 0) {
      const words = f.outbox[0];
      keep(id, f);
      if (words.given !== undefined) {
        const at = await by.read();
        if (at) {
          look(id, f, at);
          continue;
        }
      } else {
        const sent = by;
        let there = false;
        let gone = false;
        let changedSince = false;
        f.sending = true;
        const landed = await sent.send((at) => {
          see(at);
          if (f.outbox[0] !== words) return null; // given up while it waited its turn, or not to be put back any more
          const now = fieldText(at, id);
          gone = now === null;
          there = now === words.text;
          changedSince = Boolean(words.left) && now !== words.over;
          if (now === null || there || changedSince) return null;
          if (!words.back) f.tried = [...f.tried.filter((one) => one.text !== words.text), { text: words.text, over: now }];
          return edit(at, id, f, words.text);
        }).catch(() => null);
        f.sending = false;
        if (f.outbox[0] !== words) continue; // given up on its way
        if (landed || there) {
          if (f.outbox.length === 1) answer(f, landed ?? project);
          f.outbox.shift();
          f.base = words.text;
          f.tried = [];
          f.failed = false;
          tries = 0;
          keep(id, f);
          if (landed && project && landed.revision > project.revision) project = landed; // also when no page is open to see it
          changed();
          if (landed && sent !== by) await by.read(); // the page that is open now does not have it yet
          continue;
        }
        if (gone) break; // its shot was removed; an Undo brings the field back, and the words with it
        if (changedSince) {
          f.old.unshift(...toOffer(f.outbox));
          Object.assign(f, { outbox: [], tried: [], text: f.base, theirs: [], failed: false });
          keep(id, f);
          changed();
          break;
        }
        const { kind, reason } = sent.failure();
        if (!words.back && (tries >= RETRY_MS.length || kind !== "conflict")) {
          f.failed = true;
          f.reason = reason;
          answer(f, null);
        }
        changed();
      }
      if (tries >= RETRY_MS.length) break;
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
    keep(id, f);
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
      .filter(([id, f]) => id.startsWith(start) && (f.text !== f.base || f.theirs.length > 0 || f.old.length > 0))
      .map(([id, f]) => [id.slice(start.length), f.text])),
    /** The field is on screen with the project's text `value`; called as it draws. */
    attach(id: string, value: string, options: FieldOptions) {
      const f = fields.get(id) ?? add(id, value);
      f.value = value;
      f.options = options;
    },
    type: (id: string, text: string) => on(id, (f) => {
      goOn(f);
      f.text = text;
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
      f.composing = false;
      flush(id, f);
      f.text = last(f);
    }),
    /** Take this text instead of what is in the field; what was there is saved first, so Undo has it. */
    put: (id: string, text: string) => on(id, (f) => {
      goOn(f);
      line(f, true);
      f.text = text;
      if (f.theirs.includes(text) || !f.old.includes(text)) f.theirs = [];
      f.old = f.old.filter((one) => one !== text);
      flush(id, f);
    }),
    keepMine: (id: string) => on(id, (f) => {
      goOn(f);
      f.theirs = [];
    }),
    /** Give up words that could not be saved, or the ones offered: the field shows the project's text. */
    discard: (id: string) => on(id, (f) => {
      if (f.failed) {
        // Those before the ones in the field were saved for Undo ("Use this text"): offered, not given up with them.
        f.old.unshift(...toOffer(f.outbox).slice(1));
        f.outbox = f.tried.map((words) => ({ ...words, given: words.over }));
        Object.assign(f, { tried: [], text: last(f), theirs: [], failed: false });
        f.wake?.();
        if (f.outbox.length > 0) void run(id, f);
      } else f.old = f.old.slice(1);
      keep(id, f);
    }),
    /** The project is deleted: nothing is sent or kept any more. */
    forget() {
      for (const f of fields.values()) {
        clearTimeout(f.timer);
        Object.assign(f, { outbox: [], tried: [], old: [], theirs: [], text: f.base, failed: false });
      }
      left.length = 0;
      forgetKept(projectId);
    },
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
      if (f.outbox.length > 0 && project) post(edit(project, id, f, last(f)));
    }),
  };
}
