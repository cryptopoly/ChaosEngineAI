import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { pass, renderHook, setHidden, stubPage } from "./renderHook";
import { useLlamaCudaInstall } from "../useLlamaCudaInstall";
import { useLtx2Install } from "../useLtx2Install";
import { useMfluxInstall } from "../useMfluxInstall";
import { useMtplxInstall } from "../useMtplxInstall";
import { useTensorfoldInstall } from "../useTensorfoldInstall";
import { useVllmInstall } from "../useVllmInstall";

// FE-4: one status request that failed during an install stopped its progress and turned the Install button back on
// while the install went on, and four of the hooks did not see an install that was already running.
const POLL_MS = 1500;
const NOT_ANSWERING = "The backend did not answer. Check that it is running, then try again.";
const RESTARTED = "Interrupted (the app restarted)";

interface Job { phase: string; done: boolean; error: string | null; message: string; percent: number }
interface Shown {
  job: Job | null;
  status: { installed: boolean } | null;
  installing: boolean;
  /** What the panel prints in red: the hook's own error, or the job's. */
  failure: string | null;
  install: () => Promise<void>;
  /** What the page calls when it opens; the last two hooks do it by themselves. */
  open: () => Promise<void>;
}
interface Case {
  name: string;
  start: string;
  status: string;
  use: (onInstalled: () => void) => Shown;
  /** These read their state as soon as they are shown; the others wait for the page to ask. */
  readsByItself?: boolean;
  tellsInstalled?: boolean;
}

const CASES: Case[] = [
  {
    name: "mflux", start: "install-mflux", status: "mflux-status", tellsInstalled: true,
    use: (onInstalled) => {
      const h = useMfluxInstall(onInstalled);
      return {
        job: h.mfluxJob, status: h.mfluxStatus, installing: h.installingMflux, failure: h.mfluxJob?.error ?? null,
        install: h.handleInstallMflux, open: h.refreshMfluxStatus,
      };
    },
  },
  {
    name: "ltx2", start: "install-ltx2", status: "ltx2-status", tellsInstalled: true,
    use: (onInstalled) => {
      const h = useLtx2Install(onInstalled);
      return {
        job: h.ltx2Job, status: h.ltx2Status, installing: h.installingLtx2, failure: h.ltx2Job?.error ?? null,
        install: h.handleInstallLtx2, open: h.refreshLtx2Status,
      };
    },
  },
  {
    name: "tensorfold", start: "install-tensorfold", status: "tensorfold-status", tellsInstalled: true,
    use: (onInstalled) => {
      const h = useTensorfoldInstall(onInstalled);
      return {
        job: h.tensorfoldJob, status: h.tensorfoldStatus, installing: h.installingTensorfold,
        failure: h.tensorfoldJob?.error ?? null, install: () => h.handleInstallTensorfold(["vision"]),
        open: h.refreshTensorfoldStatus,
      };
    },
  },
  {
    name: "mtplx", start: "install-mtplx", status: "mtplx-status", tellsInstalled: true,
    use: (onInstalled) => {
      const h = useMtplxInstall(onInstalled);
      return {
        job: h.mtplxJob, status: h.mtplxStatus, installing: h.installingMtplx, failure: h.mtplxJob?.error ?? null,
        install: h.handleInstallMtplx, open: h.refreshMtplxStatus,
      };
    },
  },
  {
    name: "llama-cuda", start: "install-llama-cuda", status: "llama-cuda-status", readsByItself: true,
    use: () => {
      const h = useLlamaCudaInstall(true);
      return {
        job: h.job, status: h.status, installing: h.running, failure: h.error || (h.job?.error ?? null),
        install: h.install, open: async () => undefined,
      };
    },
  },
  {
    name: "vllm", start: "install-vllm", status: "vllm-status", readsByItself: true,
    use: () => {
      const h = useVllmInstall(true);
      return {
        job: h.job, status: h.status, installing: h.running, failure: h.error || (h.job?.error ?? null),
        install: h.install, open: async () => undefined,
      };
    },
  },
];

const IDLE: Job = { phase: "idle", done: false, error: null, message: "", percent: 0 };
const RUNNING: Job = { ...IDLE, phase: "installing", message: "Installing", percent: 40 };

const wait = (ms: number) => (ms ? new Promise((resolve) => setTimeout(resolve, ms)) : Promise.resolve());

/** The backend's side: one install job, and a switch for "does not answer". */
class FakeBackend {
  job: Job = IDLE;
  installed = false;
  answers = true;
  refusal: string | null = null;
  /** How long an answer to a start, to a question about the job, or about what is installed, is on its way. */
  startMs = 0;
  jobMs = 0;
  statusMs = 0;
  losesStartAnswer = false;
  /** So many of the next questions about what is installed get no answer. */
  dropsStatus = 0;
  /** The same for the questions about the job. */
  dropsJob = 0;
  requests: string[] = [];
  /** What the last start carried. */
  startBody: unknown = null;

  async answer(url: string, init?: RequestInit): Promise<Response> {
    const path = url.replace(/^.*\/api\//, "");
    if (path === "auth/session") return Response.json({ apiToken: "t" });
    const name = `${init?.method ?? "GET"} ${path.replace(/^setup\//, "")}`;
    this.requests.push(name);
    if (!this.answers) throw new TypeError("Failed to fetch");
    if (name.startsWith("POST")) {
      this.startBody = init?.body ? JSON.parse(String(init.body)) : null;
      if (this.refusal) return Response.json({ detail: this.refusal }, { status: 409 });
      this.job = this.job.done || this.job.phase === "idle" ? { ...RUNNING, percent: 0 } : this.job;
      const started = this.job;
      await wait(this.startMs);
      if (this.losesStartAnswer) throw new Error("Request timed out after 15s");
      return Response.json(started);
    }
    if (!path.endsWith("/status")) {
      const { installed } = this;
      await wait(this.statusMs);
      if (this.dropsStatus-- > 0) throw new TypeError("Failed to fetch");
      return Response.json({ installed, supported: true });
    }
    const current = this.job;
    await wait(this.jobMs);
    if (this.dropsJob-- > 0) throw new TypeError("Failed to fetch");
    return Response.json(current);
  }

  finish() {
    this.installed = true;
    this.job = { ...RUNNING, phase: "done", done: true, percent: 100, message: "Ready" };
  }

  count(name: string): number {
    return this.requests.filter((request) => request === name).length;
  }
}

/** The page would show an Install button that can be pressed. */
const offers = (shown: Shown) => shown.status?.installed === false && !shown.installing;

let backend: FakeBackend;

beforeEach(() => {
  vi.useFakeTimers();
  stubPage();
  backend = new FakeBackend();
  vi.stubGlobal("fetch", (url: string, init?: RequestInit) => backend.answer(String(url), init));
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe.each(CASES)("the $name install", ({ start, status, use, readsByItself, tellsInstalled }) => {
  const JOB = `GET ${start}/status`;
  const onInstalled = vi.fn();

  /** The page opens: the hook is mounted and the page asks for the state. */
  async function openPage() {
    const page = await renderHook(() => use(onInstalled));
    await pass(20, () => void page.now.open());
    return page;
  }

  async function openAndInstall() {
    const page = await openPage();
    await pass(20, () => void page.now.install());
    expect(page.now.installing).toBe(true);
    return page;
  }

  beforeEach(() => onInstalled.mockReset());

  it("asks for nothing until its page does", async () => {
    const page = await renderHook(() => use(onInstalled));
    await pass(10 * POLL_MS);
    if (!readsByItself) expect(backend.requests).toEqual([]);
    else expect(backend.requests.sort()).toEqual([JOB, `GET ${status}`].sort());
    await page.close();
  });

  it("goes from start to end, then reads the state again and stops asking", async () => {
    const page = await openAndInstall();
    backend.job = { ...RUNNING, percent: 70 };
    await pass(POLL_MS);
    expect(page.now.job?.percent).toBe(70);
    backend.finish();
    await pass(POLL_MS + 20);
    expect(page.now.installing).toBe(false);
    expect(page.now.job?.phase).toBe("done");
    expect(page.now.failure).toBeNull();
    expect(page.now.status?.installed).toBe(true);
    expect(onInstalled).toHaveBeenCalledTimes(tellsInstalled ? 1 : 0);
    const asked = backend.count(JOB);
    await pass(10 * POLL_MS);
    expect(backend.count(JOB)).toBe(asked);
    await page.close();
  });

  it("carries on through one failed status request", async () => {
    const page = await openAndInstall();
    backend.answers = false;
    await pass(POLL_MS);
    expect(page.now.installing).toBe(true);
    expect(page.now.failure).toBeNull();
    backend.answers = true;
    backend.job = { ...RUNNING, percent: 80 };
    await pass(POLL_MS);
    expect(page.now.job?.percent).toBe(80);
    backend.finish();
    await pass(POLL_MS + 20);
    expect(page.now.job?.phase).toBe("done");
    await page.close();
  });

  it("after five failed requests in a row stops, says why and gives the button back", async () => {
    const page = await openAndInstall();
    backend.answers = false;
    await pass(4 * POLL_MS);
    expect(page.now.installing).toBe(true);
    await pass(POLL_MS);
    expect(page.now.installing).toBe(false);
    expect(page.now.failure).toBe(NOT_ANSWERING);
    expect(page.now.job).toMatchObject({ phase: "error", done: true, message: NOT_ANSWERING });
    const asked = backend.count(JOB);
    await pass(10 * POLL_MS);
    expect(backend.count(JOB)).toBe(asked);
    // The install went on all the time: pressing the button joins it.
    backend.answers = true;
    await pass(20, () => void page.now.install());
    expect(page.now.installing).toBe(true);
    expect(page.now.failure).toBeNull();
    await page.close();
  });

  it("shows an install that already runs when the page opens", async () => {
    backend.job = RUNNING;
    const page = await openPage();
    expect(page.now.installing).toBe(true);
    expect(page.now.job?.percent).toBe(40);
    backend.finish();
    await pass(POLL_MS + 20);
    expect(page.now.installing).toBe(false);
    expect(page.now.status?.installed).toBe(true);
    await page.close();
  });

  it("two pages show the same install, and both see it end", async () => {
    const first = await openAndInstall();
    const second = await openPage();
    expect(second.now.installing).toBe(true);
    backend.job = { ...RUNNING, percent: 55 };
    await pass(POLL_MS);
    expect([first.now.job?.percent, second.now.job?.percent]).toEqual([55, 55]);
    await first.close();
    backend.finish();
    await pass(POLL_MS + 20);
    expect(second.now.installing).toBe(false);
    expect(second.now.status?.installed).toBe(true);
    await second.close();
  });

  it("asks nothing after its page is left, and shows the install again on the way back", async () => {
    const page = await openAndInstall();
    await page.close();
    const asked = backend.requests.length;
    await pass(10 * POLL_MS);
    expect(backend.requests.length).toBe(asked);
    const again = await openPage();
    expect(again.now.installing).toBe(true);
    await again.close();
  });

  it("does not start asking when the page is left before the start is answered", async () => {
    const page = await openPage();
    backend.startMs = 500;
    await pass(20, () => void page.now.install());
    expect(page.now.installing).toBe(true);
    await page.close();
    const asked = backend.count(JOB);
    await pass(10 * POLL_MS);
    expect(backend.count(`POST ${start}`)).toBe(1);
    expect(backend.count(JOB)).toBe(asked);
  });

  it("gives the reason of an install that failed, also to a page opened afterwards", async () => {
    const page = await openAndInstall();
    backend.job = { ...RUNNING, phase: "error", done: true, error: "Only 3 GB free" };
    await pass(POLL_MS + 20);
    expect(page.now.installing).toBe(false);
    expect(page.now.failure).toBe("Only 3 GB free");
    expect(onInstalled).not.toHaveBeenCalled();
    await page.close();
    const again = await openPage();
    expect(again.now.installing).toBe(false);
    expect(again.now.failure).toBe("Only 3 GB free");
    await again.close();
  });

  it("says why an install could not start, and forgets it on the next try", async () => {
    const page = await openPage();
    backend.refusal = "A model is loaded. Unload it first.";
    await pass(20, () => void page.now.install().catch(() => undefined));
    expect(page.now.installing).toBe(false);
    expect(page.now.failure).toBe("A model is loaded. Unload it first.");
    backend.refusal = null;
    backend.answers = false;
    await pass(20, () => void page.now.install().catch(() => undefined));
    expect(page.now.failure).toBe(NOT_ANSWERING);
    backend.answers = true;
    await pass(20, () => void page.now.install());
    expect(page.now.installing).toBe(true);
    expect(page.now.failure).toBeNull();
    await page.close();
  });

  it("shows the install when it started but the answer to the start was lost", async () => {
    const page = await openPage();
    backend.losesStartAnswer = true;
    await pass(20, () => void page.now.install().catch(() => undefined));
    expect(page.now.installing).toBe(true);
    expect(page.now.failure).toBeNull();
    backend.finish();
    await pass(POLL_MS + 20);
    expect(page.now.job?.phase).toBe("done");
    await page.close();
  });

  it("ends when the backend restarted in the middle and no longer knows the install", async () => {
    const page = await openAndInstall();
    backend.answers = false;
    await pass(2 * POLL_MS);
    backend.answers = true;
    backend.job = IDLE;
    await pass(POLL_MS + 20);
    expect(page.now.installing).toBe(false);
    expect(page.now.failure).toBe(RESTARTED);
    const asked = backend.count(JOB);
    await pass(10 * POLL_MS);
    expect(backend.count(JOB)).toBe(asked);
    await page.close();
  });

  it("rests while the window is hidden and catches up at once when it shows", async () => {
    const page = await openAndInstall();
    await setHidden(true);
    const asked = backend.count(JOB);
    backend.finish();
    await pass(20 * POLL_MS);
    expect(backend.count(JOB)).toBe(asked);
    expect(page.now.installing).toBe(true);
    await setHidden(false);
    await pass(20);
    expect(page.now.installing).toBe(false);
    expect(page.now.status?.installed).toBe(true);
    await page.close();
  });

  it("a late answer about the job before does not undo a start", async () => {
    backend.job = { ...RUNNING, phase: "error", done: true, error: "old" };
    backend.jobMs = 200;
    const page = await renderHook(() => use(onInstalled));
    await pass(20, () => {
      void page.now.open();
      void page.now.install();
    });
    expect(page.now.installing).toBe(true);
    await pass(400);
    expect(page.now.installing).toBe(true);
    expect(page.now.failure).toBeNull();
    await page.close();
  });

  it("never offers an install that already runs, however late the answer about it comes", async () => {
    backend.job = RUNNING;
    backend.jobMs = 3000;
    const page = await openPage();
    await pass(20, () => void page.now.open());
    await pass(4000);
    expect(page.now.installing).toBe(true);
    expect(page.now.status?.installed).toBe(false);
    expect(page.renders.filter(offers)).toEqual([]);
    await page.close();
  });

  it("finds an install that already runs when the first request about it fails", async () => {
    backend.job = RUNNING;
    backend.dropsJob = 1;
    const page = await openPage();
    await pass(POLL_MS + 20);
    expect(page.now.installing).toBe(true);
    expect(page.now.job?.percent).toBe(40);
    expect(page.renders.filter(offers)).toEqual([]);
    await page.close();
  });

  it("does not follow an install when its page was left before the answer about it came", async () => {
    backend.job = RUNNING;
    backend.jobMs = 500;
    const page = await openPage();
    await page.close();
    const asked = backend.requests.length;
    await pass(10 * POLL_MS);
    expect(backend.requests.length).toBe(asked);
  });

  it("does not offer the install again at its end, also when the request for what is installed fails", async () => {
    const page = await openAndInstall();
    const before = page.renders.length;
    let installingWhenTold = !tellsInstalled;
    onInstalled.mockImplementation(async () => {
      await wait(500);
      installingWhenTold = page.now.installing;
    });
    backend.finish();
    backend.statusMs = 300;
    backend.dropsStatus = 2;
    await pass(POLL_MS + 20);
    expect(page.now.installing).toBe(true);
    await pass(3 * POLL_MS);
    expect(page.now.installing).toBe(false);
    expect(page.now.job?.phase).toBe("done");
    expect(page.now.failure).toBeNull();
    expect(page.now.status?.installed).toBe(true);
    expect(page.renders.slice(before).filter(offers)).toEqual([]);
    expect(backend.count(`POST ${start}`)).toBe(1);
    expect(onInstalled).toHaveBeenCalledTimes(tellsInstalled ? 1 : 0);
    // The launch settings know a TensorFold install only from what this call reads again.
    expect(installingWhenTold).toBe(true);
    await page.close();
  });

  it("says that the backend is gone when nobody can tell what is installed, and shows the end once it is back", async () => {
    const page = await openAndInstall();
    backend.finish();
    backend.dropsStatus = 5;
    await pass(6 * POLL_MS);
    expect(page.now.installing).toBe(false);
    expect(page.now.failure).toBe(NOT_ANSWERING);
    if (!readsByItself) {
      // Back after a restart: that install was not interrupted, it had finished.
      backend.job = IDLE;
      await pass(20, () => void page.now.open());
      expect(page.now.failure).toBeNull();
      expect(page.now.job?.phase).toBe("done");
      expect(page.now.status?.installed).toBe(true);
    }
    await page.close();
  });

  it("tells its page about an install that finished while the backend did not answer", async () => {
    if (readsByItself) return; // these two are covered below, with the app's word that the backend is back
    const page = await openAndInstall();
    backend.answers = false;
    await pass(6 * POLL_MS);
    expect(page.now.failure).toBe(NOT_ANSWERING);
    backend.answers = true;
    backend.finish();
    await pass(20, () => void page.now.open());
    expect(page.now.installing).toBe(false);
    expect(page.now.failure).toBeNull();
    expect(page.now.job?.phase).toBe("done");
    expect(page.now.status?.installed).toBe(true);
    expect(onInstalled).toHaveBeenCalledTimes(tellsInstalled ? 1 : 0);
    await page.close();
  });

  it("asks nothing more when the page is left while it asks what is installed", async () => {
    const page = await openAndInstall();
    backend.finish();
    backend.dropsStatus = 100;
    await pass(POLL_MS + 20);
    await page.close();
    const asked = backend.requests.length;
    await pass(10 * POLL_MS);
    expect(backend.requests.length).toBe(asked);
  });

  it("does not show the failure before while a new try is on its way", async () => {
    const page = await openAndInstall();
    backend.job = { ...RUNNING, phase: "error", done: true, error: "Only 3 GB free" };
    await pass(POLL_MS + 20);
    backend.startMs = 500;
    await pass(20, () => void page.now.install());
    expect(page.now.installing).toBe(true);
    expect(page.now.failure).toBeNull();
    expect(page.now.job).toBeNull();
    await page.close();
  });

  it("does not offer an install that ended between the two questions of a page that opens", async () => {
    backend.job = RUNNING;
    backend.dropsJob = 1;
    const page = await openPage();
    backend.finish();
    await pass(POLL_MS + 20);
    expect(page.now.installing).toBe(false);
    expect(page.now.status?.installed).toBe(true);
    expect(page.renders.filter(offers)).toEqual([]);
    await page.close();
  });

  it("a late answer about what is installed, asked before the end, does not offer the install again", async () => {
    backend.job = RUNNING;
    backend.statusMs = 4000;
    const page = await openPage();
    backend.statusMs = 0;
    backend.finish();
    await pass(POLL_MS + 20);
    expect(page.now.status?.installed).toBe(true);
    await pass(4000);
    expect(page.now.status?.installed).toBe(true);
    expect(page.renders.filter(offers)).toEqual([]);
    await page.close();
  });

  it("forgets why an install could not start when the page asks again and the backend answers", async () => {
    if (readsByItself) return; // covered below, with the app's word that the backend is back
    const page = await openPage();
    backend.answers = false;
    await pass(20, () => void page.now.install().catch(() => undefined));
    await pass(20, () => void page.now.open());
    await pass(6 * POLL_MS);
    expect(page.now.failure).toBe(NOT_ANSWERING);
    backend.answers = true;
    await pass(20, () => void page.now.open());
    expect(page.now.failure).toBeNull();
    expect(offers(page.now)).toBe(true);
    await page.close();
  });

  it("keeps why an install could not start when the page had asked before the press", async () => {
    backend.dropsJob = 1;
    const page = await openPage(); // asks about the job again after a while
    backend.refusal = "A model is loaded. Unload it first.";
    await pass(20, () => void page.now.install().catch(() => undefined));
    await pass(2 * POLL_MS);
    expect(page.now.failure).toBe("A model is loaded. Unload it first.");
    await page.close();
  });

  it("forgets a failure when the install was done from another page meanwhile", async () => {
    if (readsByItself) return;
    const page = await openAndInstall();
    backend.job = { ...RUNNING, phase: "error", done: true, error: "Only 3 GB free" };
    await pass(POLL_MS + 20);
    expect(page.now.failure).toBe("Only 3 GB free");
    backend.finish();
    await pass(20, () => void page.now.open());
    expect(page.now.failure).toBeNull();
    expect(page.now.status?.installed).toBe(true);
    await page.close();
  });

  it("forgets the install it had lost once another one is started", async () => {
    if (readsByItself) return;
    const page = await openAndInstall();
    backend.answers = false;
    await pass(6 * POLL_MS);
    backend.answers = true;
    backend.job = IDLE;
    backend.refusal = "A model is loaded. Unload it first.";
    await pass(20, () => void page.now.install().catch(() => undefined));
    await pass(20, () => void page.now.open());
    expect(page.now.failure).toBeNull();
    await page.close();
  });

  it("reads what is installed after an install that failed", async () => {
    const page = await openAndInstall();
    backend.job = { ...RUNNING, phase: "error", done: true, error: "Only 3 GB free" };
    const asked = backend.count(`GET ${status}`);
    await pass(POLL_MS + 20);
    expect(backend.count(`GET ${status}`)).toBe(asked + 1);
    await page.close();
  });

  it("reads what is installed after a restart in the middle", async () => {
    const page = await openAndInstall();
    backend.job = IDLE;
    backend.installed = true;
    await pass(POLL_MS + 20);
    expect(page.now.failure).toBe(RESTARTED);
    expect(page.now.status?.installed).toBe(true);
    await page.close();
  });
});

it("the TensorFold start carries the extra pieces it was asked for", async () => {
  const page = await renderHook(() => useTensorfoldInstall());
  await pass(20, () => void page.now.handleInstallTensorfold(["vision"]));
  expect(backend.startBody).toEqual({ extras: ["vision"] });
  await page.close();
});

it("only the vLLM panel shows how an install went that had finished before it opened", async () => {
  backend.finish();
  const vllm = await renderHook(() => useVllmInstall(true));
  const llamaCuda = await renderHook(() => useLlamaCudaInstall(true));
  await pass(20);
  expect([vllm.now.job?.phase, llamaCuda.now.job]).toEqual(["done", null]);
  expect([vllm.now.status?.installed, llamaCuda.now.status?.installed]).toEqual([true, true]);
  await vllm.close();
  await llamaCuda.close();
});

// The panels in Settings stay open while the backend is away, and ask again when the app says it is back.
describe.each([
  { name: "llama-cuda", use: useLlamaCudaInstall },
  { name: "vllm", use: useVllmInstall },
])("the $name panel after a long outage", ({ use }) => {
  async function loseBackend() {
    let online = true;
    const page = await renderHook(() => use(online));
    await pass(20);
    await pass(20, () => void page.now.install());
    backend.answers = false;
    await pass(8 * POLL_MS);
    expect(page.now.job?.error).toBe(NOT_ANSWERING);
    backend.answers = true;
    return {
      page,
      back: async () => {
        online = false;
        await page.again();
        online = true;
        await page.again();
        await pass(20);
      },
    };
  }

  it("no longer says that the backend does not answer after a start that it missed", async () => {
    let online = true;
    const page = await renderHook(() => use(online));
    await pass(20);
    backend.answers = false;
    await pass(20, () => void page.now.install());
    expect(page.now.error).toBe(NOT_ANSWERING);
    backend.answers = true;
    online = false;
    await page.again();
    online = true;
    await page.again();
    await pass(20);
    expect(page.now.error).toBeNull();
    await page.close();
  });

  it("says that the install was interrupted when the backend had restarted", async () => {
    const { page, back } = await loseBackend();
    backend.job = IDLE;
    await back();
    expect(page.now.running).toBe(false);
    expect(page.now.job).toMatchObject({ phase: "error", error: RESTARTED, message: RESTARTED });
    await page.close();
  });

  it("goes on showing the install when it still runs", async () => {
    const { page, back } = await loseBackend();
    await back();
    expect(page.now.running).toBe(true);
    expect(page.now.job?.error).toBeNull();
    await page.close();
  });

  it("shows the end of an install that finished meanwhile", async () => {
    const { page, back } = await loseBackend();
    backend.finish();
    await back();
    expect(page.now.running).toBe(false);
    expect(page.now.job).toMatchObject({ phase: "done", error: null });
    expect(page.now.status?.installed).toBe(true);
    await page.close();
  });
});
