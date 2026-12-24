import type { Page } from "@playwright/test";

/** What the pretended desktop shell answers. */
export interface ShellSetup {
  /** The version the update server offers; none: the app is up to date. */
  update?: { version: string; notes?: string };
  /** The update server cannot be reached, or answers this error. */
  checkError?: string;
  /** The sidecar died at the start, until the page asks for a restart. */
  startupError?: string;
}

interface PretendedShell {
  setup: ShellSetup;
  calls: string[];
  send(event: string): void;
  /** The next checks wait for `answerCheck`. */
  holdCheck(): void;
  answerCheck(): void;
  /** Bytes of 1000. */
  chunk(bytes: number): void;
  downloaded(): void;
  downloadFails(reason: string): void;
  installFails: string | null;
}

/**
 * The page as in the desktop app, with Tauri's calls answered here: nothing is downloaded, installed, restarted or
 * closed. The real shell is Rust and has its own tests (src-tauri).
 */
export async function desktopShell(page: Page, setup: ShellSetup = {}): Promise<void> {
  await page.addInitScript((given) => {
    const all = window as unknown as Record<string, unknown> & { shell: PretendedShell };
    let last = 0;
    let index = 0;
    let channel = 0;
    let settle = { resolve: (_rid: number) => {}, reject: (_reason: string) => {} };
    let begin = () => {};
    let held = Promise.resolve();
    let release = () => {};
    const begun = new Promise<void>((resolve) => { begin = resolve; });
    const heard: Record<string, number[]> = {};
    const callback = (id: number) => all[`_${id}`] as (value: unknown) => void;
    const tell = (message: unknown) => callback(channel)({ index: index++, message });
    all.isTauri = true;
    all.shell = {
      setup: given,
      calls: [],
      send: (event) => (heard[event] ?? []).forEach((id) => callback(id)({ event, id, payload: null })),
      holdCheck: () => { held = new Promise((resolve) => { release = resolve; }); },
      answerCheck: () => release(),
      chunk: (chunkLength) => void begun.then(() => tell({ event: "Progress", data: { chunkLength } })),
      downloaded: () => void begun.then(() => settle.resolve(8)),
      downloadFails: (reason) => void begun.then(() => settle.reject(reason)),
      installFails: null,
    };
    const answer = async (command: string, args: Record<string, never>): Promise<unknown> => {
      const { setup, calls } = all.shell;
      if (/^plugin:(updater|process|dialog)|close|open$|restart_backend|reveal/.test(command)) calls.push(command);
      switch (command) {
        case "backend_runtime_info":
          return { apiBase: "", port: 0, managedByTauri: true, launcherMode: "embedded", started: !setup.startupError, processRunning: !setup.startupError, startupError: setup.startupError ?? null, logPath: "/tmp/chaosengine-backend.log" };
        case "restart_backend_sidecar":
          delete setup.startupError;
          return null;
        case "plugin:updater|check":
          await held;
          if (setup.checkError) throw setup.checkError;
          return setup.update ? { rid: 7, currentVersion: "0.10.0", version: setup.update.version, body: setup.update.notes ?? "" } : null;
        case "plugin:updater|download":
          channel = (args.onEvent as { id: number }).id;
          index = 0;
          tell({ event: "Started", data: { contentLength: 1000 } });
          return new Promise((resolve, reject) => {
            settle = { resolve, reject };
            begin();
          });
        case "plugin:updater|install":
          if (all.shell.installFails) throw all.shell.installFails;
          return null;
        case "plugin:event|listen":
          (heard[args.event as string] ??= []).push(args.handler as number);
          return args.handler;
        case "plugin:event|unlisten":
          heard[args.event as string] = (heard[args.event as string] ?? []).filter((id) => id !== args.eventId);
          return null;
        default:
          return null;
      }
    };
    all.__TAURI_EVENT_PLUGIN_INTERNALS__ = { unregisterListener: () => undefined };
    all.__TAURI_INTERNALS__ = {
      metadata: { currentWindow: { label: "main" }, currentWebview: { label: "main", windowLabel: "main" } },
      transformCallback: (heardBy: unknown) => { last += 1; all[`_${last}`] = heardBy; return last; },
      unregisterCallback: () => undefined,
      convertFileSrc: (file: string) => file,
      invoke: answer,
    };
  }, setup);
}

/** One thing happens in the shell. */
export function inShell(page: Page, act: (shell: PretendedShell) => void): Promise<void> {
  return page.evaluate(`(${act.toString()})(window.shell)`);
}

export function shellCalls(page: Page): Promise<string[]> {
  return page.evaluate(() => (window as unknown as { shell: PretendedShell }).shell.calls);
}
