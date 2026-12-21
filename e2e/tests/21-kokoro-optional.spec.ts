import { mkdirSync } from "node:fs";
import path from "node:path";
import { test, expect } from "./fixtures";
import type { Page } from "@playwright/test";
import { goTo } from "./helpers";
import { ADA, mockVoiceApi } from "./voiceMocks";

// D-75: Kokoro is an optional add-on of the voice runtime and a fallback voice setting (called the backup voice since
// 25 November) replaces the fixed Kokoro fallback. Voice setup's "Choose parts" has the Kokoro tick box, ticked by the
// Basic install preset; after install it is one of the parts (unticking removes it); the backup voice is chosen in
// Chat's Voice popover (the chat voices left Voices on purpose, 15723877, D0142), whose drawer also offers "No backup
// voice". Desktop and 375 px. Every voice route is mocked: nothing is installed, downloaded or removed.
// E2E_KOKORO_SHOTS=1 also writes the desktop screenshots to e2e/screenshots/voice-makeover/ (d-kokoro-*.png).

const SHOTS = process.env.E2E_KOKORO_SHOTS === "1" ? path.resolve(__dirname, "..", "screenshots", "voice-makeover") : "";
const IDLE_JOB = {
  phase: "idle", phaseLabel: "idle", phaseIndex: 0, phaseTotal: 5, percent: 0,
  message: "", error: null, log: [], startedAt: 0, finishedAt: 0, running: false, extras: [],
};
const PARTS = (kokoroGb: number) => [
  { id: "packages", sizeGb: 1.92 }, { id: "kokoro", sizeGb: kokoroGb }, { id: "turns", sizeGb: 0.002 }, { id: "speakers", sizeGb: 0.036 },
];
const KOKORO = "Quick voices (Kokoro, about 330 MB)";

async function openRuntime(page: Page, patch: Record<string, unknown>) {
  await page.route("**/api/voice/runtime", async (route) => {
    const response = await route.fetch();
    const body = await response.json();
    const runtime = body.runtime ?? body;
    Object.assign(runtime, {
      lane: "mlx", installed: true, sttAvailable: true, ttsAvailable: true, ttsModelInstalled: true, vadAvailable: true,
      speakersAvailable: true, updateAvailable: false, installedAt: "2026-11-09T09:00:00", install: IDLE_JOB, workerPid: null,
      extras: [
        { id: "kokoro", label: "Kokoro quick voices", installed: true },
        { id: "chinese", label: "Mandarin Chinese voices", installed: false },
      ],
      parts: PARTS(0.33), inMemory: [],
      ...patch,
    });
    await route.fulfill({ response, json: body });
  });
  await goTo(page, "Voice", "Models");
  await expect(page.getByRole("heading", { name: "Voice setup" })).toBeVisible();
  // The add-on tick boxes sit under the closed "Choose parts".
  const parts = page.locator(".voice-setup__parts details").first();
  await parts.locator(":scope > summary").click();
  await expect(parts).toHaveAttribute("open", "");
}

/** Chat's Voice popover, open. */
async function openPopover(page: Page) {
  await goTo(page, "Chat", "Chat");
  await page.locator(".voice-popover__button").click();
  const popover = page.locator(".voice-popover__panel");
  await expect(popover).toBeVisible();
  return popover;
}

/** One "Voices in Chat" line of the popover, by its label. */
const line = (page: Page, what: string) =>
  page.locator(".voice-popover__line", { has: page.locator(".voice-popover__what", { hasText: new RegExp(`^${what}$`) }) });

async function fits(page: Page) {
  const sideways = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  expect(sideways).toBeLessThanOrEqual(0);
}

async function shot(page: Page, selector: string, name: string, phone: boolean) {
  if (!SHOTS || phone) return;
  mkdirSync(SHOTS, { recursive: true });
  await page.locator(selector).first().screenshot({ path: path.join(SHOTS, name) });
}

for (const phone of [false, true]) {
  test.describe(phone ? "375 px" : "desktop", () => {
    test.use({ viewport: phone ? { width: 375, height: 812 } : { width: 1280, height: 900 } });

    test("install: Kokoro is a tick box, on by default; unticked, the runtime installs without it", async ({ page }) => {
      const bodies: unknown[] = [];
      await page.route("**/api/voice/install", (route) => {
        bodies.push(route.request().postDataJSON());
        return route.fulfill({ json: IDLE_JOB });
      });
      await openRuntime(page, {
        installed: false, sttAvailable: false, ttsAvailable: false, ttsModelInstalled: false, parts: [], installedAt: null,
        extras: [
          { id: "kokoro", label: "Kokoro quick voices", installed: false },
          { id: "chinese", label: "Mandarin Chinese voices", installed: false },
        ],
      });
      // Once the model list is in, Full (with the natural voice model) is offered first; the Basic preset (the runtime
      // with the quick voices) keeps the sizes to the runtime and its add-ons.
      await expect(page.getByRole("radio", { name: /^Full for this GPU/ })).toBeChecked();
      await page.getByRole("radio", { name: /^Basic: quick voices/ }).check();
      const kokoro = page.getByRole("checkbox", { name: KOKORO });
      await expect(kokoro).toBeChecked();
      await expect(page.getByRole("checkbox", { name: /Mandarin Chinese quick voices/ })).not.toBeChecked();
      // One size source (runtimeSize.ts): the base plus each ticked add-on, so it changes with the ticks.
      const install = page.locator(".voice-setup").getByRole("button", { name: /^Install, about/ });
      await expect(install).toHaveText("Install, about 2.6 GB");
      await fits(page);
      await shot(page, ".voice-runtime", "d-kokoro-runtime-install.png", phone);
      await install.click();
      await expect.poll(() => bodies).toEqual([{ extras: ["kokoro"] }]);
      await kokoro.uncheck();
      await expect(install).toHaveText("Install, about 2.3 GB");
      await install.click();
      await expect.poll(() => bodies).toEqual([{ extras: ["kokoro"] }, { extras: [] }]);
    });

    test("installed: Kokoro is an add-on; unticking removes it; without it the runtime is healthy", async ({ page }) => {
      const removed: unknown[] = [];
      await page.route("**/api/voice/extras/remove", (route) => {
        removed.push(route.request().postDataJSON());
        return route.fulfill({ json: { removed: "kokoro", packages: [], files: ["prince-canuma/Kokoro-82M"], freedGb: 0.33 } });
      });
      await openRuntime(page, {});
      const kokoro = page.getByRole("checkbox", { name: KOKORO });
      await expect(kokoro).toBeChecked();
      await expect(page.getByText(/Kokoro quick voices 0\.3 GB/)).toBeVisible();
      await expect(page.locator('[data-model-id="kokoro"]')).toContainText("an add-on of the voice runtime");
      await fits(page);
      await shot(page, ".voice-runtime", "d-kokoro-runtime-installed.png", phone);
      await kokoro.click();
      await expect.poll(() => removed).toEqual([{ extra: "kokoro" }]);

      await page.unrouteAll({ behavior: "ignoreErrors" });
      await openRuntime(page, {
        ttsModelInstalled: false, parts: PARTS(0),
        extras: [{ id: "kokoro", label: "Kokoro quick voices", installed: false }, { id: "chinese", label: "Mandarin Chinese voices", installed: false }],
      });
      await expect(page.getByRole("checkbox", { name: KOKORO })).not.toBeChecked();
      await expect(page.getByText(/Installed, checked OK/)).toBeVisible();
      await expect(page.getByRole("button", { name: "Repair Voice setup" })).toHaveCount(0);
      await expect(page.getByText(/the Kokoro quick voices are not installed/)).toBeVisible();
      const row = page.locator('[data-model-id="kokoro"]');
      await expect(row).toContainText("Not installed");
      await expect(row).toContainText("Tick it under Voice setup > Choose parts.");
      await fits(page);
      await shot(page, ".voice-runtime", "d-kokoro-runtime-without.png", phone);
    });

    test("Chat: the Backup line picks any allowed voice or none", async ({ page }) => {
      const seen = await mockVoiceApi(page, { installed: ["qwen3-tts-0.6b", "qwen3-tts-custom-0.6b"], clones: [ADA], ttsVoice: "qwen3:Ryan" });
      const popover = await openPopover(page);
      const backup = line(page, "Backup");
      await expect(backup).toContainText("Heart");
      await expect(popover).toContainText("the backup voice Heart reads instead");
      await fits(page);
      await shot(page, ".voice-popover__panel", "d-kokoro-voices-strip.png", phone);

      await backup.getByRole("button", { name: "Change Backup" }).click();
      const drawer = page.getByRole("dialog", { name: "Choose the backup voice" });
      await expect(drawer).toBeVisible();
      await expect(drawer.getByRole("radio", { name: /Design a voice/ })).toHaveCount(0);
      await expect(drawer.getByRole("radio", { name: /^Ada\b/ }).first()).toBeVisible();
      await drawer.getByRole("button", { name: "No backup voice" }).click();
      await expect.poll(() => seen.fallbackVoices).toEqual([""]);
      await expect(drawer).toHaveCount(0);
      await expect(backup).toContainText("None set");
      await expect(popover).toContainText("No backup voice is set");
      await shot(page, ".voice-popover__panel", "d-kokoro-voices-strip-none.png", phone);

      await backup.getByRole("button", { name: "Change Backup" }).click();
      await page.getByRole("dialog", { name: "Choose the backup voice" }).getByRole("radio", { name: /^Ryan/ }).first().click();
      await expect.poll(() => seen.fallbackVoices).toEqual(["", "qwen3:Ryan"]);
      await expect(backup).toContainText("Ryan");
      await expect(popover).toContainText("the backup voice Ryan reads instead");
      await fits(page);
    });

    test("without Kokoro: no backup voice in effect, and the voice list's Quick group says how to add it", async ({ page }) => {
      await mockVoiceApi(page, { installed: ["qwen3-tts-0.6b", "qwen3-tts-custom-0.6b"], ttsVoice: "qwen3:Ryan", noKokoro: true });
      await goTo(page, "Voice", "Studio");
      await page.getByRole("tab", { name: "Voices", exact: true }).click();
      await expect(page.locator("#voice-group-quick")).toBeVisible();
      await expect(page.getByText(/The Kokoro quick voices are not installed/)).toBeVisible();
      await expect(page.locator('[data-voice-row="af_heart"]')).toHaveCount(0);
      await fits(page);
      await shot(page, ".voice-voices", "d-kokoro-voices-without.png", phone);

      const popover = await openPopover(page);
      await expect(line(page, "Backup")).toContainText("None set");
      await expect(popover).toContainText("No backup voice is set");
    });

    test("Chat: the Voice popover has a Backup line", async ({ page }) => {
      await mockVoiceApi(page, { installed: ["qwen3-tts-0.6b", "qwen3-tts-custom-0.6b"], ttsVoice: "qwen3:Ryan", fallbackVoice: "", ready: true });
      const popover = await openPopover(page);
      await expect(line(page, "Backup")).toContainText("None set");
      await expect(popover).toContainText("No backup voice is set");
      await fits(page);
    });
  });
}
