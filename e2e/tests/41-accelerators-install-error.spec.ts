import { test, expect } from "./fixtures";
import { mkdirSync } from "node:fs";
import path from "node:path";
import { openApp, SHOTS_DIR } from "./helpers";

// FU-241 review of the Boost Pack on Windows (2026-11-19): a failed install showed only an "Install failed" badge
// and the reason was never visible. The row now shows the message (and the pip output when there is one) under
// the row. Nunchaku and SageAttention are not pip packages: since f607168c their rows say "Manual setup" and offer
// no Install button, so the failure path is checked on a row that has one.

test("Boost Pack: a failed install shows why, under its row", async ({ page }) => {
  await page.route("**/api/setup/install-package", async (route) => {
    const body = route.request().postDataJSON() as { package: string };
    if (body.package === "kvpress") {
      await route.fulfill({
        status: 400,
        json: { detail: "kvpress could not be installed: no wheel matches this Python." },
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

  const row = page.locator('tr[data-accelerator-id="kvpress"]');
  await row.getByRole("button", { name: /Install/ }).click();
  const why = page.locator('tr[data-accelerator-error="kvpress"]');
  await expect(why.getByRole("alert")).toContainText("no wheel matches this Python");

  const tri = page.locator('tr[data-accelerator-id="triattention"]');
  await tri.getByRole("button", { name: /Install/ }).click();
  const triWhy = page.locator('tr[data-accelerator-error="triattention"]');
  await expect(triWhy.getByRole("alert")).toBeVisible();
  await triWhy.getByText(/show output/).click();
  await expect(triWhy).toContainText("No matching distribution found for triton");
  mkdirSync(SHOTS_DIR, { recursive: true });
  await page.locator(".accelerator-boost-pack, table").first().screenshot({ path: path.join(SHOTS_DIR, "accelerators-install-error.png") });
});
