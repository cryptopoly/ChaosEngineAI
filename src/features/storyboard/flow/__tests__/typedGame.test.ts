/**
 * ST-11: two windows of a project and an agent change one text at random, saves are answered late, refused or lost,
 * and pages are loaded or opened again in between. In the end every text a person typed is in the project's history or offered
 * under the field, unless that person typed on from it or gave it up.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { createTypedWords, SAVE_PAUSE_MS } from "../../typedWords";

const ID = "overview:brief";
const GAMES = 150;

/** Numbers from 0 to 1, the same ones for the same seed (mulberry32). */
function random(seed: number) {
  let a = seed;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

type Answer = "ok" | "away" | "lost";

async function play(seed: number) {
  const next = random(seed);
  const chance = (p: number) => next() < p;
  const log: string[] = [];
  const server = { text: "start", revision: 1, held: new Set(["start"]) };
  const typedByAPerson = new Set<string>(); // and not given up
  let made = 0;
  const write = (text: string) => { server.text = text; server.revision += 1; server.held.add(text); };
  const read = () => ({ revision: server.revision, plan: { brief: server.text } }) as never;

  /** `own`: the texts this window's person put in the field, and those a page that is gone left for it. */
  function open(name: string, own = new Set<string>()) {
    for (const [, text] of (localStorage.getItem("chaosengine.studio.typedWords") ?? "").matchAll(/"text":"([^"]*)"/g)) own.add(text);
    let project = read() as { revision: number; plan: { brief: string } };
    let failure: "conflict" | "failed" | null = null;
    let queue: Promise<unknown> = Promise.resolve();
    const waiting: Array<(how: Answer) => void> = [];
    let gone = false;
    const see = () => {
      if (gone) return;
      typed.attach(ID, project.plan.brief, {});
      typed.see(project as never);
    };
    const typed = createTypedWords({
      projectId: "p",
      failure: () => ({ kind: failure, reason: null }),
      send: (build) => {
        const turn = queue.then(async () => {
          const edit = build(project as never);
          if (!edit) return null;
          const { revision } = project;
          const text = String((edit[1] as { brief: string }).brief);
          const how = await new Promise<Answer>((resolve) => waiting.push(resolve));
          const taken = how !== "away" && revision === server.revision;
          if (taken) write(text);
          if (gone) return new Promise<null>(() => undefined);
          failure = how !== "ok" ? "failed" : taken ? null : "conflict";
          if (how === "ok") {
            project = read();
            see();
          }
          return how === "ok" && taken ? (project as never) : null;
        });
        queue = turn;
        return turn;
      },
    });
    typed.attach(ID, project.plan.brief, {});
    typed.see(project as never);
    return {
      name, typed, waiting,
      own,
      get text() { return typed.read(ID)?.text ?? project.plan.brief; },
      get theirs() { return typed.read(ID)?.theirs ?? []; },
      get old() { return typed.read(ID)?.old ?? null; },
      read: () => { project = read(); see(); },
      close(arrives: boolean) {
        typed.closing(ID, ([, args]) => { if (arrives && project.revision === server.revision) write(String((args as { brief: string }).brief)); });
        gone = true;
      },
    };
  }
  type Page = ReturnType<typeof open>;

  const pages = [open("A"), open("B")];
  const giveUp = (text: string | null) => { if (text !== null && !server.held.has(text)) typedByAPerson.delete(text); };
  const act = async (at: Page, i: number) => {
    const roll = next();
    if (roll < 0.3) {
      const text = chance(0.5) ? `${at.text} +${++made}` : `t${++made}`;
      log.push(`${at.name} types ${text} over ${at.text}`);
      giveUp(at.text); // typed on from it
      typedByAPerson.add(text);
      at.own.add(text);
      at.typed.type(ID, text);
    } else if (roll < 0.4) {
      log.push(`${at.name} leaves`);
      at.typed.leave(ID);
    } else if (roll < 0.55) {
      log.push("time passes");
      await vi.advanceTimersByTimeAsync(chance(0.5) ? SAVE_PAUSE_MS : 200);
    } else if (roll < 0.75) {
      const how: Answer = chance(0.6) ? "ok" : chance(0.5) ? "away" : "lost";
      if (at.waiting.length > 0) log.push(`${at.name} gets ${how}`);
      at.waiting.shift()?.(how);
    } else if (roll < 0.8) {
      const text = `agent${++made}`;
      log.push(text);
      write(text);
    } else if (roll < 0.86) {
      log.push(`${at.name} reads`);
      at.read();
    } else if (roll < 0.89) {
      const how: Answer = chance(0.5) ? "ok" : chance(0.5) ? "away" : "lost";
      log.push(`${at.name} leaves for the list and opens the project again${at.waiting.length > 0 ? `, its save gets ${how}` : ""}`);
      at.typed.leave(ID);
      const stopped = at.typed.stop();
      while (at.waiting.length > 0) {
        at.waiting.shift()!(how);
        await vi.advanceTimersByTimeAsync(0);
      }
      await stopped;
      pages[i] = open(at.name, at.own);
    } else if (roll < 0.93) {
      const arrives = chance(0.3);
      const landed = at.waiting.length > 0 && chance(0.3);
      log.push(`${at.name} is loaded again${landed ? ", its save landed" : ""}${arrives ? ", its last request may arrive" : ""}`);
      if (landed) at.waiting.shift()?.("lost");
      await vi.advanceTimersByTimeAsync(0);
      at.close(arrives);
      pages[i] = open(at.name, at.own);
    } else if (at.theirs.length > 0) {
      const text = at.theirs[Math.floor(next() * at.theirs.length)];
      log.push(chance(0.5) ? `${at.name} uses ${text}` : `${at.name} keeps theirs`);
      if (log[log.length - 1].includes(" uses ")) {
        at.own.add(text);
        at.typed.put(ID, text);
      } else at.typed.keepMine(ID);
    } else if (at.typed.read(ID)?.failed) {
      log.push(`${at.name} discards ${at.text}`);
      giveUp(at.text);
      at.typed.discard(ID);
    } else if (at.old !== null) {
      const { old } = at;
      if (chance(0.6)) {
        log.push(`${at.name} puts ${old} back`);
        at.own.add(old);
        at.typed.put(ID, old);
      } else {
        log.push(`${at.name} gives ${old} up`);
        giveUp(old);
        at.typed.discard(ID);
      }
    }
    await vi.advanceTimersByTimeAsync(0);
    for (const one of pages) {
      // "Your words stay in the field" is only there while they do.
      if (one.theirs.length > 0 && !one.own.has(one.text)) throw new Error(`${one.name}: a notice over ${one.text}\n${log.join("\n")}`);
    }
  };
  const settle = async () => {
    for (let round = 0; round < 12; round += 1) {
      for (const at of pages) {
        at.read();
        at.typed.leave(ID);
        at.typed.retry();
        await vi.advanceTimersByTimeAsync(0);
        while (at.waiting.length > 0) {
          at.waiting.shift()!("ok");
          await vi.advanceTimersByTimeAsync(0);
        }
      }
      await vi.advanceTimersByTimeAsync(20_000);
    }
  };
  for (let step = 0; step < 40; step += 1) {
    const i = chance(0.5) ? 0 : 1;
    await act(pages[i], i);
  }
  await settle();
  pages.forEach((at, i) => { at.close(false); pages[i] = open(at.name, at.own); });
  await settle();

  const offered = new Set<string>();
  for (const at of pages) {
    for (let text = at.old; text !== null; text = at.old) {
      offered.add(text);
      at.typed.discard(ID);
    }
  }
  const lost = Array.from(typedByAPerson).filter((text) => !server.held.has(text) && !offered.has(text));
  return { lost, log, texts: pages.map((at) => at.text), server };
}

describe("two windows, an agent and a backend that comes and goes", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    const storage = new Map<string, string>();
    vi.stubGlobal("localStorage", {
      getItem: (key: string) => storage.get(key) ?? null, setItem: (key: string, value: string) => void storage.set(key, value),
      removeItem: (key: string) => void storage.delete(key), clear: () => storage.clear(),
    });
  });
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it(`loses no word in ${GAMES} games`, { timeout: 60_000 }, async () => {
    for (let seed = 1; seed <= GAMES; seed += 1) {
      localStorage.clear();
      vi.clearAllTimers();
      const { lost, log, texts, server } = await play(seed);
      expect(lost, `game ${seed}\n${log.join("\n")}`).toEqual([]);
      expect(texts, `game ${seed}\n${log.join("\n")}`).toEqual([server.text, server.text]);
      expect(localStorage.getItem("chaosengine.studio.typedWords"), `game ${seed}`).toBeNull();
    }
  });
});
