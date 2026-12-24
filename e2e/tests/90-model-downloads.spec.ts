import { existsSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";
import type { Locator, Page, Route } from "@playwright/test";
import { test, expect } from "./fixtures";
import { API_BASE, RUN_HOME, TOKEN, answerAppConfirm, goTo, openApp, openMenuIfCompact, rowMenuItem } from "./helpers";

// Finding and downloading a model does what the click said: a double click starts one download and does not pause it, the
// keyboard stays with the model while its row moves, deleting more than 1 GB asks, and the search says what it left out.
// The downloads and Hugging Face are stand-ins; nothing is downloaded.

interface Record {
  repo: string;
  state: "downloading" | "completed" | "failed" | "cancelled";
  progress: number;
  downloadedGb: number;
  totalGb: number;
  error: string | null;
  retrying?: boolean;
}

/** The backend's download routes of one page, with the calls the page made. */
async function mockDownloads(page: Page, prefix: string) {
  const world = { records: new Map<string, Record>(), calls: [] as string[], gb: 0.4, hold: null as Promise<void> | null };
  const put = (repo: string, change: Partial<Record>) => {
    const record = { repo, state: "downloading", progress: 0.1, downloadedGb: world.gb, totalGb: 20, error: null, ...world.records.get(repo), ...change } as Record;
    world.records.set(repo, record);
    return record;
  };
  const answer = (name: string, act: (repo: string) => unknown) => async (route: Route) => {
    const { repo, downloadOnly } = route.request().postDataJSON();
    world.calls.push(`${name}${downloadOnly ? " download only" : ""} ${repo}`);
    if (world.hold) await world.hold;
    await route.fulfill({ json: act(repo) as object });
  };
  await page.route(`**/api/${prefix}/download`, answer("download", (repo) => ({ download: put(repo, { state: "downloading" }) })));
  await page.route(`**/api/${prefix}/download/cancel`, answer("cancel", (repo) => ({ download: put(repo, { state: "cancelled" }) })));
  await page.route(`**/api/${prefix}/download/delete`, answer("delete", (repo) => {
    world.records.delete(repo);
    return { result: { repo, deleted: true, state: "cancelled" } };
  }));
  await page.route(`**/api/${prefix}/download/status`, (route) => route.fulfill({ json: { downloads: [...world.records.values()] } }));
  return { ...world, world, put };
}

const button = (row: Locator, action: string) => row.locator(`button[data-action="${action}"]`);
/** Again until it works: within half a second of a click on Download or a menu item, a click at the same place does nothing. */
const until = (act: () => Promise<void>) => expect(act).toPass();
const askToDelete = (page: Page, row: Locator) => until(async () => {
  await (await rowMenuItem(row, "Delete download")).click({ timeout: 1000 });
  await expect(page.getByRole("alertdialog")).toBeVisible({ timeout: 1000 });
});
const focused = (page: Page) => page.evaluate(() => document.activeElement?.getAttribute("aria-label") ?? document.activeElement?.textContent ?? "");

test.describe("Pictures: a row that starts to download moves up", () => {
  test("a double click on Download starts that model and nothing else", async ({ page }) => {
    const downloads = await mockDownloads(page, "images");
    await goTo(page, "Images", "Models");
    const rows = page.locator("[data-model-id]", { has: page.locator('button[data-action="download"]:enabled') });
    const id = await rows.nth(1).getAttribute("data-model-id");
    const row = page.locator(`[data-model-id="${id}"]`);
    await button(row, "download").scrollIntoViewIfNeeded();
    await page.evaluate(() => {
      const times: number[] = ((window as unknown as { clicks: number[] }).clicks = []);
      window.addEventListener("click", (event) => times.push(event.timeStamp), true);
    });
    await button(row, "download").dblclick();
    const [first, second] = await page.evaluate(() => (window as unknown as { clicks: number[] }).clicks);
    test.skip(second - first > 450, "this computer needs too long between two clicks for a double click");
    await expect(button(row, "pause")).toBeVisible();
    // Every request of the two clicks has left the page once the page asks for the state again.
    await page.waitForResponse("**/api/images/download/status");
    expect(downloads.calls).toHaveLength(1);
    expect(downloads.calls[0]).toMatch(/^download /);
    // A click that is meant for the new button works.
    await until(async () => {
      await button(row, "pause").click({ timeout: 1000 });
      await expect(button(row, "resume")).toBeVisible({ timeout: 1000 });
    });
  });

  test("the keyboard stays with the model, and every button says which model it is for", async ({ page }) => {
    await mockDownloads(page, "images");
    await goTo(page, "Images", "Models");
    const names = await page.locator('button[data-action="download"], .model-action-menu summary').evaluateAll((all) => all.map((one) => one.getAttribute("aria-label")));
    expect(names.length).toBeGreaterThan(10);
    expect(names.filter((name) => !/^(Download.*|More actions): \S/.test(name ?? ""))).toEqual([]);

    const rows = page.locator("[data-model-id]", { has: page.locator('button[data-action="download"]:enabled') });
    const id = await rows.last().getAttribute("data-model-id");
    const row = page.locator(`[data-model-id="${id}"]`);
    const download = button(row, "download");
    const model = (await download.getAttribute("aria-label"))!.replace(/^[^:]+: /, "");
    await download.focus();
    await page.keyboard.press("Enter");
    await expect(button(row, "pause")).toBeVisible();
    await expect.poll(() => focused(page)).toMatch(new RegExp(`^Pause.*: `));
    expect(await focused(page)).toContain(model);

    // Under 1 GB: Delete download asks nothing, and the keyboard goes back with the row.
    await until(async () => {
      if (await button(row, "pause").isVisible()) await page.keyboard.press("Enter");
      await expect(button(row, "resume")).toBeVisible({ timeout: 1000 });
    });
    await expect.poll(() => focused(page)).toMatch(/^Resume.*: /);
    await until(async () => {
      if (await button(row, "resume").isVisible()) await (await rowMenuItem(row, "Delete download")).press("Enter", { timeout: 1000 });
      await expect(button(row, "download")).toBeVisible({ timeout: 1000 });
    });
    await expect.poll(() => focused(page)).toBe(`More actions: ${model}`);
  });

  test("Delete download asks first when more than 1 GB is there", async ({ page }) => {
    const downloads = await mockDownloads(page, "images");
    await goTo(page, "Images", "Models");
    const rows = page.locator("[data-model-id]", { has: page.locator('button[data-action="download"]:enabled') });
    const id = await rows.first().getAttribute("data-model-id");
    const row = page.locator(`[data-model-id="${id}"]`);
    await button(row, "download").click();
    await expect(button(row, "pause")).toBeVisible();
    const repo = downloads.calls[0].replace("download ", "");
    downloads.put(repo, { state: "cancelled", downloadedGb: 12.5, progress: 0.6 });
    await expect(button(row, "resume")).toBeVisible({ timeout: 15_000 });
    await askToDelete(page, row);
    expect(await answerAppConfirm(page, false)).toContain("12.5 GB");
    expect(downloads.calls.filter((call) => call.startsWith("delete"))).toEqual([]);
    await askToDelete(page, row);
    await answerAppConfirm(page, true);
    await expect(button(row, "download")).toBeVisible();
    // An installed model that was being downloaded again stays: the page says that only the download goes.
    expect(downloads.calls.filter((call) => call.startsWith("delete"))).toEqual([`delete download only ${repo}`]);
  });

  test("a lost connection says that the download tries again, and Pause works meanwhile", async ({ page }) => {
    const downloads = await mockDownloads(page, "images");
    await goTo(page, "Images", "Models");
    const rows = page.locator("[data-model-id]", { has: page.locator('button[data-action="download"]:enabled') });
    const id = await rows.first().getAttribute("data-model-id");
    const row = page.locator(`[data-model-id="${id}"]`);
    await button(row, "download").click();
    await expect(button(row, "pause")).toBeVisible();
    downloads.put(downloads.calls[0].replace("download ", ""), { retrying: true });
    await expect(row).toContainText(/connection/i, { timeout: 15_000 });
    await until(async () => {
      await button(row, "pause").click({ timeout: 1000 });
      await expect(button(row, "resume")).toBeVisible({ timeout: 1000 });
    });
  });
});

test.describe("Chat: search on Hugging Face", () => {
  const repo = "someone/Crowfeather-9B-GGUF";
  const model = {
    repo, name: "Crowfeather-9B-GGUF", provider: "someone", link: `https://huggingface.co/${repo}`, format: "GGUF", kind: "quantized",
    downloads: 1200, likes: 40, lastModified: "2026-12-10T00:00:00Z", createdAt: "2026-12-01T00:00:00Z", tags: [], pipelineTag: "text-generation",
    baseModel: null, license: "mit", architecture: "llama", contextLength: 131072, paramsB: 9, gated: false, availableLocally: false,
  };
  const quant = {
    file: "Crowfeather-9B-Q4_K_M.gguf", label: "Q4_K_M", bytes: 5.6e9, downloadBytes: 5.6e9, parts: 1, projector: null, drafters: [], downloaded: false,
    fit: { status: "wont-fit", needGb: 46.2, usableGb: 24, headroomPct: -92, reason: "Weights 5.6 GB + 4.6 GB cache.", basis: "estimated" },
  };

  test("the page says what the search read and left out, and never that Hugging Face has nothing", async ({ page }) => {
    await page.route("**/api/models/hub-search*", (route) => route.fulfill({ json: { results: [], nextCursor: null, exact: false, leftOut: 30, error: null } }));
    await goTo(page, "Chat", "Models");
    await page.getByRole("searchbox").first().fill("crowfeath");
    await expect(page.getByText("30 repositories read so far, none of them a language model with every word of this search.")).toBeVisible();
    await expect(page.locator(".chat-models-page")).not.toContainText(/nothing on hugging face/i);
  });

  test("the question before a download that will not run here shows its size and the free space, and a double click on it starts one", async ({ page }) => {
    const downloads = await mockDownloads(page, "models");
    await page.route("**/api/models/hub-search*", (route) => route.fulfill({ json: { results: [model], nextCursor: null, exact: false, leftOut: 0, error: null } }));
    await page.route("**/api/models/hub-repo*", (route) => route.fulfill({
      json: { repo, info: model, quants: [quant], whole: null, best: quant.file, picked: null, freeBytes: 12.3e9, files: [{ path: quant.file, sizeBytes: quant.bytes }], error: null },
    }));
    await goTo(page, "Chat", "Models");
    await page.getByRole("searchbox").first().fill("crowfeath");
    const row = page.locator(".model-card, .models-row, [data-model-id]", { hasText: "Crowfeather-9B-GGUF" }).last();
    await row.getByRole("button", { name: /^Download/ }).first().click();
    expect(await answerAppConfirm(page, false)).toContain("The download takes 5.6 GB of disk space; 12.3 GB is free.");
    expect(downloads.calls).toEqual([]);
    await until(async () => {
      await row.getByRole("button", { name: /^Download/ }).first().click({ timeout: 1000 });
      await expect(page.getByRole("alertdialog")).toBeVisible({ timeout: 1000 });
    });
    await page.getByRole("alertdialog").getByRole("button", { name: "Download anyway" }).dblclick();
    await expect(page.locator('button[data-action="pause"]')).toBeVisible();
    await page.waitForResponse("**/api/models/download/status");
    expect(downloads.calls).toEqual([`download ${repo}`]);
  });
});

test.describe("Chat: the details window of a model family", () => {
  test("a double click on Download starts one download, and deleting more than 1 GB of it asks first", async ({ page }) => {
    const downloads = await mockDownloads(page, "models");
    await goTo(page, "Chat", "Models");
    const row = page.locator('[data-model-id^="catalog:"]', { has: page.locator('button[data-action="download"]:enabled') }).first();
    await row.locator(".models-card__toggle").click();
    await row.getByRole("button", { name: "Details", exact: true }).click();
    const window_ = page.locator(".detail-modal");
    const variant = window_.locator(".detail-variant", { has: page.getByRole("button", { name: "Download", exact: true }) }).first();
    const name = (await variant.locator("strong").first().innerText()).trim();
    const same = window_.locator(".detail-variant", { has: page.getByText(name, { exact: true }) }).first();
    await same.getByRole("button", { name: "Download", exact: true }).dblclick();
    await expect(same.getByRole("button", { name: "Pause", exact: true })).toBeVisible();
    await page.waitForResponse("**/api/models/download/status");
    expect(downloads.calls).toHaveLength(1);
    const repo = downloads.calls[0].replace("download ", "");
    downloads.put(repo, { state: "cancelled", downloadedGb: 12.5 });
    await expect(same.getByRole("button", { name: "Resume", exact: true })).toBeVisible();
    await same.getByRole("button", { name: "Delete", exact: true }).click();
    expect(await answerAppConfirm(page, false)).toContain("12.5 GB");
    expect(downloads.calls).toEqual([`download ${repo}`]);
  });
});

test.describe("Chat: two copies of one model, one of them not complete", () => {
  // The real backend and real (made-up) files in the run's own home: which folder goes is the point.
  const folder = "models--acme--Two-Copies";
  const cache = path.join(RUN_HOME, ".cache", "huggingface", "hub");
  const library = path.join(RUN_HOME, "second-library");
  const auth = { Authorization: `Bearer ${TOKEN}` };
  let before: { path: string }[];

  const files = {
    complete(root: string) {
      this.stub(root);
      writeFileSync(path.join(root, folder, "snapshots", "rev", "model.safetensors"), Buffer.alloc(3_000_000));
    },
    stub(root: string) {
      mkdirSync(path.join(root, folder, "snapshots", "rev"), { recursive: true });
      mkdirSync(path.join(root, folder, "refs"), { recursive: true });
      writeFileSync(path.join(root, folder, "refs", "main"), "rev");
      writeFileSync(path.join(root, folder, "snapshots", "rev", "config.json"), '{"model_type":"llama","architectures":["LlamaForCausalLM"]}');
      writeFileSync(path.join(root, folder, "snapshots", "rev", "tokenizer_config.json"), '{"chat_template":"x"}');
    },
    cutOff(root: string) {
      this.stub(root);
      mkdirSync(path.join(root, folder, "blobs"), { recursive: true });
      writeFileSync(path.join(root, folder, "blobs", "abc.1.incomplete"), Buffer.alloc(2_000_000));
    },
  };

  test.beforeAll(async ({ request }) => {
    const now = await (await request.get(`${API_BASE}/api/settings`, { headers: auth })).json();
    before = (now.settings ?? now).modelDirectories;
    mkdirSync(library, { recursive: true });
    const directories = [...before, { id: "second-library", label: "Library", path: library, enabled: true, source: "user" }];
    const saved = await request.patch(`${API_BASE}/api/settings`, { headers: auth, data: { modelDirectories: directories } });
    expect(saved.ok(), await saved.text()).toBe(true);
  });
  test.afterEach(() => {
    for (const root of [cache, library]) rmSync(path.join(root, folder), { recursive: true, force: true });
  });
  test.afterAll(async ({ request }) => {
    await request.patch(`${API_BASE}/api/settings`, { headers: auth, data: { modelDirectories: before } });
  });

  const bothListed = (page: Page) => expect.poll(async () => {
    await page.request.post(`${API_BASE}/api/models/rescan`, { headers: auth }).catch(() => undefined);
    const seen = await (await page.request.get(`${API_BASE}/api/workspace`, { headers: auth })).json();
    return seen.library.filter((one: { path: string }) => one.path.endsWith(folder)).length;
  }, { timeout: 30_000 }).toBe(2);
  const rowOf = (page: Page, root: string) =>
    page.locator(`[data-model-id*="${path.basename(root)}/${folder}"], [data-model-id*="${path.basename(root)}\\\\${folder}"]`);

  for (const [kind, item] of [["stub", "Delete model"], ["cutOff", "Delete download"]] as const) {
    for (const [here, there] of [[cache, library], [library, cache]]) {
      test(`${item} on a ${kind} copy in ${path.basename(here)} asks, and the complete copy in ${path.basename(there)} stays`, async ({ page }) => {
        files[kind](here);
        files.complete(there);
        await bothListed(page);
        await goTo(page, "Chat", "Models");
        const row = rowOf(page, here);
        await expect(row).toHaveCount(1);
        const remove = await rowMenuItem(row, /^Delete/);
        await expect(remove).toHaveCount(1);
        await expect(remove).toHaveText(item);
        await remove.click();
        expect(await answerAppConfirm(page, true)).toContain(path.join(path.basename(here), folder));
        await expect.poll(() => existsSync(path.join(here, folder))).toBe(false);
        expect(existsSync(path.join(there, folder, "snapshots", "rev", "model.safetensors"))).toBe(true);
        await expect(row).toHaveCount(0);
      });
    }
  }

  // Retry on the copy that is not complete makes a download the app knows, and both copies share its record. Only that
  // record is a stand-in, so nothing asks Hugging Face; the files and what deletes them are real.
  for (const [kind, action] of [["stub", "retry"], ["cutOff", "resume"]] as const) {
    for (const [here, there] of [[cache, library], [library, cache]]) {
      test(`Delete download after a failed Retry on a ${kind} copy in ${path.basename(here)} asks, and the complete copy in ${path.basename(there)} stays`, async ({ page }) => {
        files[kind](here);
        files.complete(there);
        await bothListed(page);
        let downloads: object[] = [];
        await page.route("**/api/models/download", async (route) => {
          downloads = [{ repo: route.request().postDataJSON().repo, state: "failed", progress: 0, downloadedGb: 0, totalGb: 1, error: "Hugging Face refused it." }];
          await route.fulfill({ json: { download: downloads[0] } });
        });
        await page.route("**/api/models/download/status", (route) => route.fulfill({ json: { downloads } }));
        await page.route("**/api/models/download/delete", (route) => {
          downloads = [];
          return route.continue();
        });
        await goTo(page, "Chat", "Models");
        const row = rowOf(page, here);
        await button(row, action).click();
        await expect(row).toContainText("Hugging Face refused it.");
        await askToDelete(page, row);
        expect(await answerAppConfirm(page, true)).toContain(path.join(path.basename(here), folder));
        await expect.poll(() => existsSync(path.join(here, folder))).toBe(false);
        expect(existsSync(path.join(there, folder, "snapshots", "rev", "model.safetensors"))).toBe(true);
        await expect(row).toHaveCount(0);
        await expect(rowOf(page, there)).toHaveCount(1);
      });
    }
  }

  test("Delete download of a newer version over a whole model does not say that the folder goes", async ({ page }) => {
    const repo = "acme/Two-Copies";
    files.cutOff(cache); // what the library sees while one part of the newer version is here
    files.complete(library);
    await bothListed(page);
    await page.route("**/api/models/download/status", (route) => route.fulfill({ json: { downloads: [
      { repo, state: "cancelled", progress: 0.5, downloadedGb: 2.5, totalGb: 5, error: null, hadModel: true },
    ] } }));
    let sent: object | null = null;
    await page.route("**/api/models/download/delete", (route) => {
      sent = route.request().postDataJSON();
      return route.fulfill({ json: { result: { repo, state: "deleted" } } });
    });
    await goTo(page, "Chat", "Models");
    await askToDelete(page, rowOf(page, cache));
    const asked = await answerAppConfirm(page, true);
    expect(asked).toContain("2.5 GB");
    expect(asked).not.toContain(folder);
    await expect.poll(() => sent).toEqual({ repo });
  });
});

const saveLocale = (page: Page, locale: string) =>
  page.request.patch(`${API_BASE}/api/settings`, { headers: { Authorization: `Bearer ${TOKEN}` }, data: { locale } });

test.afterAll(async ({ request }) => {
  await request.patch(`${API_BASE}/api/settings`, { headers: { Authorization: `Bearer ${TOKEN}` }, data: { locale: "system" } });
});

for (const size of [{ width: 1100, height: 760 }, { width: 390, height: 844 }]) {
  for (const theme of ["dark", "light"]) {
    test(`a download that tries again reads well at ${size.width} px, ${theme}, German`, async ({ page }) => {
      await page.setViewportSize(size);
      const downloads = await mockDownloads(page, "images");
      await openApp(page); // the terms, in English
      expect((await saveLocale(page, "de")).ok()).toBe(true);
      await page.reload();
      await expect(page.locator("html")).toHaveAttribute("lang", "de");
      await openMenuIfCompact(page);
      await page.locator(".nav-group-header", { hasText: "Bilder" }).click();
      await page.locator(".nav-child-button", { hasText: /^Modelle$/ }).click();
      await page.evaluate((name) => document.documentElement.setAttribute("data-theme", name), theme);
      const rows = page.locator("[data-model-id]", { has: page.locator('button[data-action="download"]:enabled') });
      const id = await rows.first().getAttribute("data-model-id");
      const row = page.locator(`[data-model-id="${id}"]`);
      await button(row, "download").click();
      await expect(button(row, "pause")).toBeVisible();
      downloads.put(downloads.calls[0].replace("download ", ""), { retrying: true });
      await expect(row).toContainText(/Verbindung/i, { timeout: 15_000 });
      expect(await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)).toBeLessThanOrEqual(0);
      await row.scrollIntoViewIfNeeded();
      await page.screenshot({ path: test.info().outputPath(`retry-${size.width}-${theme}.png`) });
      await saveLocale(page, "system");
    });
  }
}
