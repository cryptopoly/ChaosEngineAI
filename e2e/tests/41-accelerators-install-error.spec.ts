import { test, expect } from "./fixtures";
import { mkdirSync } from "node:fs";
import path from "node:path";
import { openApp, SHOTS_DIR } from "./helpers";

// FU-241 review of the Boost Pack on Windows (2026-11-19): a failed install showed only an "Install failed" badge
// and the reason was never visible. The row now shows the message (and the pip output when there is one) under
// the row. Nunchaku and SageAttention are not pip packages: since f607168c their rows say "Manual setup" and offer
// no Install button, so the failure path is checked on a row that has one. D0160: kvpress has no row, and
// TriAttention (no native Windows build) has none on Windows. The CUDA rows show only on a host with an NVIDIA
// GPU (93c05188), so the run patches the workspace to a Windows PC with one; the result does not depend on the
// machine running the test.

test("Boost Pack: a failed install shows why, under its row", async ({ page }) => {
  await page.route("**/api/workspace", async (route) => {
    const response = await route.fetch();
    const body = await response.json();
    body.system = { ...body.system, platform: "Windows", arch: "x86_64", gpuVramTotalGb: 24 };
    await route.fulfill({ response, json: body });
  });
  // Nothing reads as installed, so the DFlash (CUDA) row offers Install even where vLLM is set up.
  await page.route("**/api/setup/refresh-capabilities", (route) =>
    route.fulfill({ json: { capabilities: { mlxAvailable: false } } }),
  );
  let attempts = 0;
  await page.route("**/api/setup/install-package", async (route) => {
    attempts += 1;
    if (attempts === 1) {
      await route.fulfill({
        status: 400,
        json: { detail: "vllm could not be installed: no wheel matches this Python." },
      });
    } else {
      await route.fulfill({
        json: { ok: false, output: "ERROR: No matching distribution found for triton", capabilities: {} },
      });
    }
  });
  await openApp(page);
  await page.getByRole("navigation", { name: "Primary" }).getByRole("button", { name: "Settings", exact: true }).click();
  await page.getByRole("tab", { name: "Accelerators" }).click();

  const manual = page.locator('tr[data-accelerator-id="nunchaku"]');
  await expect(manual).toBeVisible();
  await expect(manual).toContainText("Manual setup");
  await expect(manual.getByRole("button", { name: /Install/ })).toHaveCount(0);
  await expect(page.locator('tr[data-accelerator-id="kvpress"]')).toHaveCount(0);
  await expect(page.locator('tr[data-accelerator-id="triattention"]')).toHaveCount(0);
  // Apple Silicon rows do not show on this host.
  await expect(page.locator('tr[data-accelerator-id="dflash-mlx"]')).toHaveCount(0);

  const row = page.locator('tr[data-accelerator-id="dflash-cuda"]');
  await row.getByRole("button", { name: /Install/ }).click();
  const why = page.locator('tr[data-accelerator-error="dflash-cuda"]');
  await expect(why.getByRole("alert")).toContainText("no wheel matches this Python");

  await row.getByRole("button", { name: "Retry" }).click();
  await expect(why.getByRole("alert")).toBeVisible();
  await why.getByText(/show output/).click();
  await expect(why).toContainText("No matching distribution found for triton");
  mkdirSync(SHOTS_DIR, { recursive: true });
  await page.locator(".accelerator-boost-pack, table").first().screenshot({ path: path.join(SHOTS_DIR, "accelerators-install-error.png") });
});
