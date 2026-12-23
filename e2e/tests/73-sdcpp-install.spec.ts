import { test, expect } from "./fixtures";
import type { Page } from "@playwright/test";
import { openApp, primaryNav } from "./helpers";

// Settings > Accelerators > stable-diffusion.cpp (D0297): Install with its size, progress, Cancel, a plain error with
// Try again, and Remove. The backend's answers are scripted here, so nothing is downloaded.

const SIZE = 48_775_825;
const idle = { phase: "idle", running: false, cancelling: false, bytesDone: 0, bytesTotal: 0, errorCode: null, error: null, startedAt: 0, finishedAt: 0 };
const nothing = {
  source: null, path: null, installed: false, removable: false, installedBuild: null, pinnedBuild: 1278, updateAvailable: false,
  ownBuildOutdated: null, brokenOwnBuild: null, canInstall: true, reasonCode: null, reason: null, kind: "metal", downloadBytes: SIZE,
  buildScript: "scripts/build-sdcpp.sh", job: idle,
};

test("Install button for stable-diffusion.cpp: cancel, failure, try again, remove", async ({ page }) => {
  let state: Record<string, unknown> = nothing;
  const asked: string[] = [];
  const downloading = { ...nothing, job: { ...idle, phase: "downloading", running: true, bytesDone: 12_000_000, bytesTotal: SIZE } };
  await page.route("**/api/setup/sdcpp**", async (route) => {
    const request = route.request();
    if (request.method() === "OPTIONS") return route.continue();
    const step = `${request.method()} ${new URL(request.url()).pathname.replace("/api/setup/sdcpp", "")}`;
    if (request.method() !== "GET") asked.push(step);
    if (step === "POST /install") state = downloading;
    if (step === "POST /cancel") state = { ...nothing, removable: true, job: { ...idle, phase: "cancelled" } };
    if (step === "DELETE ") state = nothing;
    await route.fulfill({ json: state, headers: { "access-control-allow-origin": "*" } });
  });

  await openApp(page);
  await (await primaryNav(page)).getByRole("button", { name: "Settings", exact: true }).click();
  await page.getByRole("tab", { name: "Accelerators" }).or(page.getByRole("button", { name: "Accelerators" })).first().click();
  const card = cardOf(page);
  // With the keyboard: the focus stays on the button while it turns from Install to Cancel and back.
  await card.getByRole("button", { name: "Install (48.8 MB)" }).focus();
  await page.keyboard.press("Enter");
  await expect(card.getByText("Downloading: 12 MB of 48.8 MB")).toBeVisible();
  await expect(card.getByRole("progressbar")).toBeVisible();
  await expect(card.getByRole("button", { name: "Cancel" })).toBeFocused();

  await page.keyboard.press("Enter");
  await expect(card.getByText("The install was cancelled.")).toBeVisible();
  await expect(card.getByRole("button", { name: /^Install/ })).toBeFocused();

  // The card asks again by itself while an install runs, and shows how it ended.
  await card.getByRole("button", { name: /^Install/ }).click();
  await expect(card.getByText(/^Downloading/)).toBeVisible();
  state = { ...nothing, job: { ...idle, phase: "error", errorCode: "network", error: "Could not download it (timed out)." } };
  await expect(card.getByRole("status").filter({ hasText: "Check your internet connection" })).toBeVisible();

  await card.getByRole("button", { name: /^Try again/ }).click();
  await expect(card.getByText(/^Downloading/)).toBeVisible();
  state = { ...nothing, source: "installed", path: "/x/sd-cli", installed: true, removable: true, installedBuild: 1278, job: { ...idle, phase: "done" } };
  await expect(card.getByText("Installed: build 1278.")).toBeVisible();
  await expect(card.getByRole("button", { name: /^Install/ })).toHaveCount(0);

  await card.getByRole("button", { name: "Remove the downloaded build" }).click();
  await expect(card.getByRole("button", { name: /^Install/ })).toBeVisible();
  expect(asked).toEqual(["POST /install", "POST /cancel", "POST /install", "POST /install", "DELETE "]);
});

test("Where there is no ready-made build, the card gives the reason and no button", async ({ page }) => {
  await page.route("**/api/setup/sdcpp", (route) => route.fulfill({
    json: { ...nothing, canInstall: false, reasonCode: "macTooOld", reason: "It needs macOS 26.", kind: null, downloadBytes: null },
    headers: { "access-control-allow-origin": "*" },
  }));
  await openApp(page);
  await (await primaryNav(page)).getByRole("button", { name: "Settings", exact: true }).click();
  await page.getByRole("tab", { name: "Accelerators" }).or(page.getByRole("button", { name: "Accelerators" })).first().click();
  await expect(cardOf(page)).toContainText("The ready-made build needs macOS 26 or newer.");
  await expect(cardOf(page).getByRole("button")).toHaveCount(0);
});

function cardOf(page: Page) {
  return page.locator("section.accelerators-boost-pack", { has: page.getByRole("heading", { name: "stable-diffusion.cpp" }) });
}
