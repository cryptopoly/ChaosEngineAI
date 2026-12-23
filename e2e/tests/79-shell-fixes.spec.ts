import type { Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { mockChat } from "./chatMocks";
import { goTo, openApp, primaryNav } from "./helpers";

// Fixes from the shell and chat review (SC-9 onwards). Mock data only: nothing is scanned, loaded or downloaded.

const model = (name: string, folder = "/Volumes/Models") => ({
  name, path: `${folder}/${name}.gguf`, format: "GGUF", quantization: "Q4_K_M", backend: "llama.cpp", sizeGb: 5, modelType: "text",
  lastModified: "2026-12-01 10:00", actions: [], directoryId: "drive", directoryLabel: "Drive", directoryPath: folder, maxContext: 32768,
});

async function openTop(page: Page, label: string): Promise<void> {
  await openApp(page);
  await (await primaryNav(page)).locator(".nav-button", { hasText: new RegExp(`^${label}`) }).click();
}

/** A workspace whose library, scan status and folders the test changes as it goes. */
async function mockLibrary(page: Page) {
  const world = { library: [model("Qwen3-8B-Q4_K_M"), model("gemma-3-4b-it-Q4_K_M")], status: "ready", away: 0, reads: 0, rescans: 0 };
  await page.route("**/api/workspace", async (route) => {
    const response = await route.fetch();
    const body = await response.json();
    world.reads += 1;
    body.library = world.library;
    body.libraryStatus = world.status;
    body.settings.modelDirectories = [
      { id: "drive", label: "Drive", path: "/Volumes/Models", enabled: true, source: "user", exists: !world.away, modelCount: 2, awayModelCount: world.away },
    ];
    await route.fulfill({ response, json: body });
  });
  await page.route("**/api/models/rescan", async (route) => {
    world.rescans += 1;
    world.status = "scanning";
    await route.fulfill({ json: { libraryStatus: "scanning", started: true } });
  });
  return world;
}

test.describe("Scan again on Chat > Models (SC-9)", () => {
  test("keeps the list while it scans, then says what changed", async ({ page }) => {
    const world = await mockLibrary(page);
    await goTo(page, "Chat", "Models");
    const button = page.getByRole("button", { name: "Scan again" });
    await button.click();
    await expect(page.getByRole("button", { name: "Scanning..." })).toBeDisabled();
    await expect(page.locator(".chat-models-page")).toContainText("gemma-3-4b-it");
    world.library = [model("Qwen3-8B-Q4_K_M"), model("Mistral-7B-Instruct-v0.3-Q4_K_M"), model("Phi-4-mini-instruct-Q4_K_M")];
    world.status = "ready";
    await expect(page.locator(".chat-models-tools")).toContainText("Scan finished: 3 chat models on disk, 2 new, 1 no longer there.", { timeout: 10_000 });
    await expect(button).toBeEnabled();
    expect(world.rescans).toBe(1);
    // Nothing keeps asking once the scan has ended.
    const reads = world.reads;
    await page.waitForTimeout(2500);
    expect(world.reads).toBe(reads);
  });

  test("a folder on a drive that is unplugged is named with the models it held", async ({ page }) => {
    const world = await mockLibrary(page);
    world.library = [];
    world.away = 12;
    await goTo(page, "Chat", "Models");
    await expect(page.locator(".chat-models-tools")).toContainText(
      "/Volumes/Models cannot be opened now, so the 12 models found there before are not listed.",
    );
    // The notice stands clear of the button above it and of what follows.
    const gaps = await page.locator(".chat-models-tools").evaluate((tools) => {
      const parts = [...tools.children, tools.nextElementSibling].filter((part) => part?.getClientRects().length);
      return parts.slice(1).map((part, i) => part!.getBoundingClientRect().top - parts[i]!.getBoundingClientRect().bottom);
    });
    expect(gaps.length).toBeGreaterThan(1);
    expect(Math.min(...gaps)).toBeGreaterThanOrEqual(8);
  });
});

test.describe("Restart asks first when work would be lost (SC-11)", () => {
  const idle = { replies: 0, jobs: [], waiting: 0, downloads: [], installs: [], unchecked: [] };

  /** Counts restarts without ending the test's own backend. */
  async function mockRestart(page: Page) {
    const world = { work: idle as Record<string, unknown> | null, restarts: 0 };
    await page.route("**/api/running-work", (route) =>
      world.work ? route.fulfill({ json: world.work }) : route.fulfill({ status: 500, json: { detail: "no" } }));
    await page.route("**/api/server/shutdown", (route) => {
      world.restarts += 1;
      return route.fulfill({ json: { status: "shutting_down" } });
    });
    return world;
  }

  for (const place of [
    { name: "Server", open: (page: Page) => openTop(page, "Server"), button: "Restart" },
    { name: "Settings > Diagnostics", open: async (page: Page) => { await openTop(page, "Settings"); await page.locator(".settings-subtab-bar [role=tab]", { hasText: "Diagnostics" }).click(); }, button: "Restart backend" },
  ]) {
    test(place.name, async ({ page }) => {
      const world = await mockRestart(page);
      world.work = { ...idle, replies: 1, jobs: [{ kind: "image", label: "Qwen-Image 2.1", step: 4, totalSteps: 40 }, { kind: "filmExport", label: "harbour.mp4, 42%", step: 0, totalSteps: 0 }], downloads: ["Qwen/Qwen3-8B-GGUF"], installs: ["gpuRuntime"] };
      await place.open(page);
      const restart = page.getByRole("button", { name: place.button, exact: true });
      const dialog = page.getByRole("alertdialog");
      await restart.click();
      await expect(dialog).toContainText("Image: Qwen-Image 2.1, step 4 of 40");
      for (const line of ["Film export: harbour.mp4, 42%", "1 chat or API reply", "Download: Qwen/Qwen3-8B-GGUF", "Install: GPU runtime"]) await expect(dialog).toContainText(line);
      await dialog.getByRole("button", { name: "Cancel" }).click();
      expect(world.restarts).toBe(0);

      world.work = null; // the check itself fails
      await restart.click();
      await expect(dialog).toContainText("could not check everything that may be running");
      await dialog.getByRole("button", { name: "Cancel" }).click();
      expect(world.restarts).toBe(0);

      world.work = idle;
      await restart.click();
      await expect.poll(() => world.restarts).toBe(1);
      await expect(dialog).toHaveCount(0);
    });
  }

  test("Settings > Storage: a saved model or data folder restarts the backend only after a yes", async ({ page }) => {
    const world = await mockRestart(page);
    world.work = { ...idle, jobs: [{ kind: "image", label: "Qwen-Image 2.1", step: 4, totalSteps: 40 }] };
    const move = { phase: "idle", percent: 0, bytesCopied: 0, bytesTotal: 0, done: false, errorCode: null, error: null, notMoved: [] };
    const storage = {
      configuredPath: "", effectivePath: "/old", effectiveHubPath: "/old/hub", defaultPath: "/old", lmstudioDir: "",
      currentHubSizeBytes: 0, currentFreeBytes: 5e9, moveJob: move as Record<string, unknown>,
    };
    await page.route("**/api/settings/storage", (route) => {
      if (route.request().method() === "GET") {
        return route.fulfill({ json: { ...storage, restartRequired: storage.configuredPath === "/new" && world.restarts === 0 } });
      }
      storage.configuredPath = "/new";
      return route.fulfill({ json: { configuredPath: "/new", restartRequired: true } });
    });
    await page.route("**/api/settings/storage/notices", (route) =>
      route.fulfill({ json: { dataFolder: { path: "/data", isDefault: false, nextPath: "/data-next", nextBringsChats: true }, notices: [] } }));
    await openTop(page, "Settings");
    await page.locator(".settings-subtab-bar [role=tab]", { hasText: "Storage" }).click();
    const dialog = page.getByRole("alertdialog");
    const asksFirst = async () => {
      await expect(dialog).toContainText("Image: Qwen-Image 2.1, step 4 of 40");
      await dialog.getByRole("button", { name: "Cancel" }).click();
      await expect(dialog).toHaveCount(0);
      expect(world.restarts).toBe(0);
    };

    await page.getByLabel("Override path (requires restart)").fill("/new");
    await page.getByRole("button", { name: "Save and restart" }).click();
    await asksFirst();
    // The path is saved; the restart it waits for is offered in both panels.
    await expect(page.getByText("Path saved.")).toBeVisible();
    const buttons = page.getByRole("button", { name: "Restart backend now" });
    await expect(buttons).toHaveCount(2);
    for (const i of [0, 1]) {
      await buttons.nth(i).click();
      await asksFirst();
    }
    await buttons.first().click();
    await dialog.getByRole("button", { name: "Restart" }).click();
    await expect.poll(() => world.restarts).toBe(1);
  });

  test("Settings > Storage: a cleared model folder still offers the restart it waits for", async ({ page }) => {
    const world = await mockRestart(page);
    world.work = { ...idle, replies: 1 };
    const move = { phase: "idle", percent: 0, bytesCopied: 0, bytesTotal: 0, done: false, errorCode: null, error: null, notMoved: [] };
    const storage = {
      configuredPath: "/old", effectivePath: "/old", effectiveHubPath: "/old/hub", defaultPath: "/default", lmstudioDir: "",
      currentHubSizeBytes: 0, currentFreeBytes: 5e9, moveJob: move as Record<string, unknown>,
    };
    await page.route("**/api/settings/storage", (route) => {
      if (route.request().method() === "GET") {
        return route.fulfill({ json: { ...storage, restartRequired: storage.configuredPath === "" && world.restarts === 0 } });
      }
      storage.configuredPath = "";
      return route.fulfill({ json: { configuredPath: "", restartRequired: true } });
    });
    await page.route("**/api/settings/storage/notices", (route) =>
      route.fulfill({ json: { dataFolder: { path: "/data", isDefault: true, nextPath: null, nextBringsChats: false }, notices: [] } }));
    await openTop(page, "Settings");
    await page.locator(".settings-subtab-bar [role=tab]", { hasText: "Storage" }).click();
    const dialog = page.getByRole("alertdialog");
    const button = page.getByRole("button", { name: "Restart backend now" });
    await expect(page.getByLabel("Override path (requires restart)")).toHaveValue("/old");
    await expect(button).toHaveCount(0);
    await page.getByLabel("Override path (requires restart)").fill("");
    await page.getByRole("button", { name: "Save and restart" }).click();
    await dialog.getByRole("button", { name: "Cancel" }).click();
    await expect(page.getByText("Path saved.")).toBeVisible();
    // The button outlives the tab: it is all that says the folder is not in use yet.
    const tab = (name: string) => page.locator(".settings-subtab-bar [role=tab]", { hasText: name });
    await tab("General").click();
    await expect(page.getByLabel("Override path (requires restart)")).toHaveCount(0);
    await tab("Storage").click();
    await button.click();
    await dialog.getByRole("button", { name: "Restart" }).click();
    await expect.poll(() => world.restarts).toBe(1);
    await expect(button).toHaveCount(0, { timeout: 20_000 }); // restarted: nothing waits any more
  });
});

test.describe("Chat header's Export menu (SC-14, SC-19)", () => {
  test("Escape and a click elsewhere close it", async ({ page }) => {
    await mockChat(page);
    await goTo(page, "Chat", "Chat");
    const menu = page.locator(".thread-export-menu");
    const summary = menu.locator("summary");
    const items = menu.locator(".thread-export-menu__content");
    await summary.click();
    await expect(items).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(items).toBeHidden();
    await expect(summary).toBeFocused();
    await summary.click();
    await page.getByRole("heading", { name: "Chats", exact: true }).click(); // takes no focus, so nothing is blurred
    await expect(items).toBeHidden();
    await summary.focus();
    await page.keyboard.press("Enter");
    await expect(items).toBeVisible();
    for (let i = 0; i < 4; i += 1) await page.keyboard.press("Tab"); // past the three formats
    await expect(items).toBeHidden();
  });
});

test.describe("At 375 px (SC-19)", () => {
  test.use({ viewport: { width: 375, height: 812 } });

  /** Left and right edge of the element, both inside the page. */
  async function insidePage(page: Page, selector: string): Promise<void> {
    const box = await page.locator(selector).first().boundingBox();
    expect(box!.x, selector).toBeGreaterThanOrEqual(0);
    expect(box!.x + box!.width, selector).toBeLessThanOrEqual(375);
  }

  test("the Export menu is inside the page and a message's buttons are 32 px", async ({ page }) => {
    await mockChat(page);
    await goTo(page, "Chat", "Chat");
    const buttons = await page.locator(".message-action-btn").all();
    expect(buttons.length).toBeGreaterThan(3);
    for (const button of buttons) {
      const box = await button.boundingBox();
      expect(Math.min(box!.width, box!.height)).toBeGreaterThanOrEqual(31.9);
      expect(box!.x + box!.width).toBeLessThanOrEqual(375);
    }
    await page.locator(".thread-export-menu summary").click();
    await insidePage(page, ".thread-export-menu__content");
  });

  test("a model row's menu is inside the page", async ({ page }) => {
    await mockLibrary(page);
    await goTo(page, "Chat", "Models");
    const menu = page.locator(".models-table .model-action-menu").first();
    await menu.scrollIntoViewIfNeeded();
    await menu.locator("summary").click();
    await insidePage(page, ".model-action-menu[open] .model-action-menu__list");
  });
});

test.describe("Hugging Face results (SC-13, SC-20)", () => {
  const repo = "someone/Huge-70B-GGUF";
  const hubModel = {
    repo, name: "Huge-70B-GGUF", provider: "someone", link: `https://huggingface.co/${repo}`, format: "GGUF", kind: "quantized",
    downloads: 1200, likes: 40, lastModified: "2026-12-10T00:00:00Z", createdAt: "2026-12-01T00:00:00Z", tags: [], pipelineTag: "text-generation",
    baseModel: null, license: "mit", architecture: "llama", contextLength: 131072, paramsB: 70, gated: false, availableLocally: false,
  };
  const quant = {
    file: "Huge-70B-Q4_K_M.gguf", label: "Q4_K_M", bytes: 41.6e9, downloadBytes: 41.6e9, parts: 1, projector: null, drafters: [], downloaded: false,
    fit: { status: "wont-fit", needGb: 46.2, usableGb: 24, headroomPct: -92, reason: "Weights 41.6 GB + 4.6 GB cache.", basis: "estimated" },
  };

  test("a size that will not fit says why and asks before it downloads", async ({ page }) => {
    await mockLibrary(page);
    const downloads: unknown[] = [];
    await page.route("**/api/models/hub-search*", (route) => route.fulfill({ json: { results: [hubModel], nextCursor: null, exact: false, error: null } }));
    await page.route("**/api/models/hub-repo*", (route) => route.fulfill({
      json: { repo, info: hubModel, quants: [quant], whole: null, best: quant.file, picked: null, files: [{ path: quant.file, sizeBytes: quant.bytes }], error: null },
    }));
    await page.route("**/api/models/hub-readme*", (route) => route.fulfill({ json: { repo, markdown: "# Huge", truncated: false, error: null } }));
    await page.route("**/api/models/download", async (route) => {
      downloads.push(route.request().postDataJSON());
      await route.fulfill({ json: { download: { repo, state: "downloading", progress: 0, downloadedGb: 0, totalGb: 41.6, error: null } } });
    });
    await goTo(page, "Chat", "Models");
    await page.getByRole("searchbox").first().fill("huge 70b");
    await expect(page.getByText(/1 repository on Hugging Face/)).toBeVisible();
    const row = page.locator(".model-card, .models-row, [data-model-id]", { hasText: "Huge-70B-GGUF" }).last();
    const dialog = page.getByRole("alertdialog");
    await row.getByRole("button", { name: /^Download/ }).first().click();
    await expect(dialog).toContainText("Won't fit. Weights 41.6 GB + 4.6 GB cache.");
    await dialog.getByRole("button", { name: "Cancel" }).click();
    expect(downloads).toEqual([]);

    await row.getByText("Huge-70B-GGUF").first().click();
    await expect(page.locator(".hub-panel__unfit")).toContainText("Won't fit.");
    const button = page.getByTestId("hub-download-quant");
    await expect(button).toHaveClass("secondary-button");
    await button.click();
    await expect(dialog).toContainText("41.6 GB of disk space");
    await dialog.getByRole("button", { name: "Download anyway" }).click();
    await expect.poll(() => downloads.length).toBe(1);
  });
});

test("Sidebar section labels read at 4.5:1 or better in both themes (SC-21)", async ({ page }) => {
  await openApp(page);
  for (const theme of ["dark", "light"]) {
    await page.evaluate((name) => document.documentElement.setAttribute("data-theme", name), theme);
    const label = page.locator(".nav-section-label").first();
    const ratio = await label.evaluate((el) => {
      const parse = (colour: string) => (colour.match(/[\d.]+/g) ?? []).map(Number);
      const lum = (rgb: number[]) => {
        const [r, g, b] = rgb.map((v) => v / 255).map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
        return 0.2126 * r + 0.7152 * g + 0.0722 * b;
      };
      let back: number[] = [];
      for (let at: Element | null = el; at; at = at.parentElement) {
        const colour = parse(getComputedStyle(at).backgroundColor);
        if ((colour[3] ?? 1) === 1) { back = colour; break; }
      }
      const style = getComputedStyle(el);
      const seen = parse(style.color).slice(0, 3).map((v, i) => v * Number(style.opacity) + back[i] * (1 - Number(style.opacity)));
      const [light, dark] = [lum(seen), lum(back.slice(0, 3))].sort((a, b) => b - a);
      return (light + 0.05) / (dark + 0.05);
    });
    expect(ratio, theme).toBeGreaterThanOrEqual(4.5);
  }
});
