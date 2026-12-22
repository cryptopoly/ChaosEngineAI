import type { Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { goTo } from "./helpers";

// Fixes from the shell and chat review (SC-9 onwards). Mock data only: nothing is scanned, loaded or downloaded.

const model = (name: string, folder = "/Volumes/Models") => ({
  name, path: `${folder}/${name}.gguf`, format: "GGUF", quantization: "Q4_K_M", backend: "llama.cpp", sizeGb: 5, modelType: "text",
  lastModified: "2026-12-01 10:00", actions: [], directoryId: "drive", directoryLabel: "Drive", directoryPath: folder, maxContext: 32768,
});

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
  });
});
