import type { Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { goTo, openApp, openTab } from "./helpers";
import { mockChat } from "./chatMocks";

// SC-4 (full review 2026-12-22): the paperclip is always there and takes documents, and pictures when the model sees
// them; a file attached before there is a thread starts one; a file dropped on the desktop window reaches the chat
// through the shell. No model runs, and the uploads are answered here.

const png = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==", "base64");
const document = (name: string) => ({ name, mimeType: "text/plain", buffer: Buffer.from("tide table") });
const picture = { name: "pier.png", mimeType: "image/png", buffer: png };

/** Collects the names of the uploaded documents, by thread. */
async function catchUploads(page: Page) {
  const uploads: { thread: string; name: string }[] = [];
  await page.route("**/api/chat/sessions/*/documents", async (route) => {
    if (route.request().method() !== "POST") return route.fulfill({ json: { documents: [] } });
    const thread = route.request().url().match(/sessions\/([^/]+)\/documents/)![1];
    const name = (route.request().postDataBuffer() ?? Buffer.from("")).toString("latin1").match(/filename="([^"]+)"/)![1];
    uploads.push({ thread, name });
    await route.fulfill({ json: { document: { id: "doc-1", filename: name, originalName: name, sizeBytes: 10, chunkCount: 1, uploadedAt: "now" } } });
  });
  return uploads;
}

const attach = (page: Page) => page.locator('.composer-attach-btn input[type="file"]');
const pictures = (page: Page) => page.locator(".composer-image-previews img");

test("a model that cannot see pictures still takes documents, and says why a picture is refused", async ({ page }) => {
  const uploads = await catchUploads(page);
  await mockChat(page, { capabilities: { supportsVision: false } });
  await goTo(page, "Chat", "Chat");
  await expect(attach(page)).toHaveAccessibleName("Attach a document (this model cannot see pictures)");
  await expect(attach(page)).not.toHaveAttribute("accept", /image/);
  await attach(page).setInputFiles([document("tides.txt"), picture]);
  await expect.poll(() => uploads).toEqual([{ thread: "session-phase5", name: "tides.txt" }]);
  await expect(page.getByText("pier.png is a picture, and this model cannot see pictures.")).toBeVisible();
  await expect(pictures(page)).toHaveCount(0);
});

test.describe("first run, no threads", () => {
  for (const [what, files, names] of [
    ["one file", [document("tides.txt")], ["tides.txt"]],
    ["several files", [document("tides.txt"), document("crew.md"), document("kit.csv")], ["tides.txt", "crew.md", "kit.csv"]],
    ["a document and a picture", [document("tides.txt"), picture], ["tides.txt"]],
  ] as const) {
    test(`${what} starts a thread and is attached to it once`, async ({ page }) => {
      const uploads = await catchUploads(page);
      await mockChat(page, { thread: false });
      await goTo(page, "Chat", "Chat");
      await expect(page.locator(".session-button")).toHaveCount(0);
      await attach(page).setInputFiles([...files]);
      await expect.poll(() => uploads.map((upload) => upload.name)).toEqual([...names]);
      expect(new Set(uploads.map((upload) => upload.thread)).size).toBe(1);
      expect(uploads[0].thread).toMatch(/^draft-/);
      await expect(pictures(page)).toHaveCount(files.length - names.length);
      await page.waitForTimeout(500);
      expect(uploads).toHaveLength(names.length);
    });
  }

  test("files dropped on the message list do the same, and the list says what it refuses", async ({ page }) => {
    const uploads = await catchUploads(page);
    await mockChat(page, { thread: false });
    await goTo(page, "Chat", "Chat");
    const dropped = await page.evaluateHandle(() => {
      const data = new DataTransfer();
      for (const name of ["tides.txt", "film.mp4"]) data.items.add(new File(["tide table"], name));
      return data;
    });
    await page.locator(".message-list").dispatchEvent("drop", { dataTransfer: dropped });
    await expect.poll(() => uploads.map((upload) => upload.name)).toEqual(["tides.txt"]);
    expect(uploads[0].thread).toMatch(/^draft-/);
    await expect(page.getByText("film.mp4")).toBeVisible();
  });

  test("when no thread can be started, it says so and keeps the files for the next one", async ({ page }) => {
    const uploads = await catchUploads(page);
    await mockChat(page, { thread: false });
    await goTo(page, "Chat", "Chat");
    await page.evaluate(() => {
      const real = Date.prototype.toLocaleString;
      Date.prototype.toLocaleString = function (this: Date, ...args: Parameters<Date["toLocaleString"]>) {
        const failing = !(window as { threadsWork?: boolean }).threadsWork && new Error().stack?.includes("handleCreateSession");
        if (failing) throw new Error("no thread");
        return real.apply(this, args);
      } as Date["toLocaleString"];
    });
    await attach(page).setInputFiles([document("tides.txt"), document("crew.md")]);
    await expect(page.getByText("A new thread could not be started. Your files are kept")).toBeVisible();
    expect(uploads).toEqual([]);
    await page.evaluate(() => { (window as { threadsWork?: boolean }).threadsWork = true; });
    await page.getByRole("button", { name: "New thread" }).first().click();
    await expect.poll(() => uploads.map((upload) => upload.name)).toEqual(["tides.txt", "crew.md"]);
  });
});

test.describe("dropped on the desktop window", () => {
  /** Stands in for the shell after the app has started: the drop events, and the one command that reads a file. */
  async function becomeDesktop(page: Page) {
    await page.evaluate((pictureBytes) => {
      const callbacks: Record<number, (event: unknown) => void> = {};
      const listeners: { id: number; event: string; handler: number }[] = [];
      let next = 1;
      const world = window as unknown as Record<string, unknown>;
      world.reads = [];
      world.isTauri = true;
      world.__TAURI_EVENT_PLUGIN_INTERNALS__ = {
        unregisterListener: (_event: string, id: number) => listeners.splice(listeners.findIndex((entry) => entry.id === id), 1),
      };
      world.__TAURI_INTERNALS__ = {
        metadata: { currentWindow: { label: "main" }, currentWebview: { label: "main", windowLabel: "main" } },
        transformCallback: (callback: (event: unknown) => void) => { callbacks[next] = callback; return next++; },
        invoke: async (command: string, args: { path?: string; event?: string; handler?: number }) => {
          if (command === "plugin:event|listen") { listeners.push({ id: next, event: args.event!, handler: args.handler! }); return next++; }
          if (command !== "read_dropped_file") return null;
          (world.reads as string[]).push(args.path!);
          if (args.path!.includes("big")) throw "tooLarge";
          return args.path!.endsWith(".png") ? pictureBytes : new TextEncoder().encode("tide table").buffer;
        },
      };
      world.fire = (event: string, payload: unknown) =>
        listeners.filter((entry) => entry.event === `tauri://${event}`).forEach((entry) => callbacks[entry.handler]({ event, id: entry.id, payload }));
      world.listening = () => listeners.filter((entry) => entry.event === "tauri://drag-drop").length;
    }, [...png]);
  }
  const fire = (page: Page, event: string, paths: string[] = []) =>
    page.evaluate(([name, list]) => (window as unknown as { fire: (event: string, payload: unknown) => void }).fire(name as string, { paths: list, position: { x: 5, y: 5 } }), [event, paths] as const);
  const listening = (page: Page) => page.evaluate(() => (window as unknown as { listening: () => number }).listening());
  const reads = (page: Page) => page.evaluate(() => (window as unknown as { reads: string[] }).reads);

  test("the chat shows where to drop, takes the files, names what it refuses, and only listens while it is open", async ({ page }) => {
    const uploads = await catchUploads(page);
    await mockChat(page);
    await openApp(page);
    await becomeDesktop(page);
    expect(await listening(page)).toBe(0);
    await openTab(page, "Chat", "Chat");
    await expect.poll(() => listening(page)).toBe(1);

    const list = page.locator(".chat-thread .message-list");
    await fire(page, "drag-enter", ["/home/me/tides.txt"]);
    await expect(list).toHaveClass(/drag-over/);
    await fire(page, "drag-leave");
    await expect(list).not.toHaveClass(/drag-over/);

    await fire(page, "drag-over");
    await fire(page, "drag-drop", ["C:\\Users\\me\\tides.txt", "/home/me/big.pdf", "/home/me/film.mp4", "/home/me/pier.png"]);
    await expect(list).not.toHaveClass(/drag-over/);
    await expect.poll(() => uploads).toEqual([{ thread: "session-phase5", name: "tides.txt" }]);
    await expect(pictures(page)).toHaveCount(1);
    await expect(page.getByText("big.pdf is too large")).toBeVisible();
    await expect(page.getByText("film.mp4 is not a file this chat can read.")).toBeVisible();
    expect(await reads(page)).toEqual(["C:\\Users\\me\\tides.txt", "/home/me/big.pdf", "/home/me/pier.png"]);

    await openTab(page, "Music and Audio", "Studio");
    await expect(page.locator(".composer")).toHaveCount(0);
    await expect.poll(() => listening(page)).toBe(0);
  });
});
