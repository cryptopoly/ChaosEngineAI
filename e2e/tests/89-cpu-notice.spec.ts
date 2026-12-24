import type { APIRequestContext } from "@playwright/test";
import { test, expect } from "./fixtures";
import { API_BASE, TOKEN, openApp } from "./helpers";

// PyTorch without CUDA beside an NVIDIA card: the notice speaks the app's language, names no command, and its buttons
// go under the text on a narrow page (IMG-20, FS-24).

const setLocale = (request: APIRequestContext, locale: string) =>
  request.patch(`${API_BASE}/api/settings`, { headers: { Authorization: `Bearer ${TOKEN}` }, data: { locale } });

test.afterEach(({ request }) => setLocale(request, "system"));

test("the notice about the processor is translated, names no command and leaves its text the width", async ({ page, request }) => {
  await page.route("**/api/system/gpu-status", (route) => route.fulfill({ json: {
    platform: "Linux", nvidiaGpuDetected: true, torchImported: true, torchCudaAvailable: false, torchMpsAvailable: false,
    cpuFallbackWarning: true, recommendation: "PyTorch here has no CUDA. pip install torch",
  } }));
  await openApp(page);
  await setLocale(request, "de");
  await page.reload();
  const notice = page.locator(".warn-banner", { hasText: "Läuft auf der CPU." });
  await expect(notice).toContainText("Bild- und Videogenerierung werden sehr langsam sein");
  await expect(notice).not.toContainText("pip install");
  for (const [width, theme] of [[1100, "light"], [1100, "dark"], [390, "light"], [390, "dark"]] as const) {
    await page.setViewportSize({ width, height: 800 });
    await page.evaluate((name) => document.documentElement.setAttribute("data-theme", name), theme);
    const [box, text, button] = await Promise.all([
      notice.boundingBox(), notice.locator("> span").boundingBox(), notice.getByRole("button").first().boundingBox(),
    ]);
    expect(text!.width).toBeGreaterThan(250);
    if (width === 390) expect(button!.y).toBeGreaterThanOrEqual(text!.y + text!.height);
    else expect(button!.y).toBeLessThan(text!.y + text!.height);
    expect(button!.x + button!.width).toBeLessThanOrEqual(box!.x + box!.width);
    await page.screenshot({ path: test.info().outputPath(`${width}-${theme}.png`) });
  }
});
