import { readFileSync } from "node:fs";
import path from "node:path";
import { test, expect } from "./fixtures";
import { API_BASE, openApp, primaryNav, RUN_HOME, TOKEN } from "./helpers";

// Settings > Providers (D0153 keeps keys in secrets.json in the profile, not in settings.json):
// - a saved Hugging Face token shows only as a masked placeholder, and "Remove token" deletes it (saving with an
//   empty field keeps a stored token, so there was no way to remove one);
// - an error from a refused save (a plain-http provider) goes once a save goes through.
// Settings save each change at once (SHELL-5, D0291): a field saves on leaving it or on Enter.

const HF = "hf_e2eSecretsTokenAbcd";

async function settings(request: import("@playwright/test").APIRequestContext) {
  const response = await request.get(`${API_BASE}/api/settings`, { headers: { Authorization: `Bearer ${TOKEN}` } });
  return (await response.json()).settings;
}

test("Hugging Face token: masked once saved, kept out of settings.json, and removable", async ({ page, request }) => {
  await openApp(page);
  await (await primaryNav(page)).locator(".nav-button", { hasText: /^Settings/ }).click();
  await page.getByRole("tab", { name: "Providers" }).click();

  // A refused save leaves its reason on screen ...
  await page.getByRole("button", { name: "+ Add provider" }).click();
  const card = page.locator(".remote-provider-card").first();
  const apiBase = card.getByLabel("API base URL (must be HTTPS)");
  await apiBase.fill("http://example.test/v1");
  await apiBase.press("Enter");
  const refused = page.getByText("Remote providers must use HTTPS unless they point to localhost.");
  await expect(refused).toBeVisible();
  await expect(apiBase).toHaveAttribute("aria-invalid", "true");

  // ... until a save goes through. Remove the provider again so later specs start with none.
  await card.getByRole("button", { name: "Remove" }).click();
  await expect(refused).toHaveCount(0);
  const field = page.getByLabel("Hugging Face token");
  await field.fill(HF);
  await field.press("Enter");
  await expect(page.getByTestId("hf-token-note")).toHaveText(/Saved/);
  await expect(field).toHaveValue("");
  await expect(field).toHaveAttribute("placeholder", `••••••••${HF.slice(-4)}`);
  expect((await settings(request)).hasHuggingFaceToken).toBe(true);
  const settingsFile = readFileSync(path.join(RUN_HOME, ".chaosengine", "settings.json"), "utf-8");
  expect(settingsFile).not.toContain(HF);
  expect(readFileSync(path.join(RUN_HOME, ".chaosengine", "secrets.json"), "utf-8")).toContain(HF);

  await page.getByRole("button", { name: "Remove token" }).click();
  await expect(page.getByRole("button", { name: "Remove token" })).toHaveCount(0);
  await expect(field).toHaveAttribute("placeholder", "hf_...");
  const after = await settings(request);
  expect(after.hasHuggingFaceToken).toBe(false);
  expect(after.remoteProviders).toEqual([]);
  expect(readFileSync(path.join(RUN_HOME, ".chaosengine", "secrets.json"), "utf-8")).not.toContain(HF);
});
