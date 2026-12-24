import type { Page, Response } from "@playwright/test";
import { test, expect } from "./fixtures";
import { API_BASE, TOKEN, openApp } from "./helpers";
import { mockImageModels, mockVideoModels, mockWorkspace } from "./libraryMocks";

// The sentences the backend writes in English come with a key (`say`, `reasonSay`, `titleKey`), and the pages say them in
// the app's language: how a model fits, what the model advice and the recommended settings say, the activity on the
// Dashboard and the line of a running picture. The sentences are read from the backend's own answers, so one that
// is new or changed is looked for too. Models are only marked as downloaded; nothing is loaded or made.

test.setTimeout(180_000);
test.use({ viewport: { width: 1400, height: 920 } });

const headers = { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" };

test.afterEach(async ({ request }) => {
  await request.patch(`${API_BASE}/api/settings`, { headers, data: { locale: "system" } });
});

/** The English sentences of an answer that carry a key. */
function sentences(node: unknown, found: Set<string>): void {
  if (Array.isArray(node)) return node.forEach((item) => sentences(item, found));
  if (!node || typeof node !== "object") return;
  const values = node as Record<string, unknown>;
  for (const [mark, fields] of [["say", ["reason", "message"]], ["reasonSay", ["reason"]], ["titleKey", ["title"]]] as const) {
    if (!values[mark]) continue;
    for (const field of fields) if (typeof values[field] === "string" && (values[field] as string).includes(" ")) found.add(values[field] as string);
  }
  Object.values(values).forEach((value) => sentences(value, found));
}

/** The text of the page and the words of its tooltips and labels. */
const words = (page: Page) => page.evaluate(() => {
  const root = document.querySelector("#main-content")!;
  const marks = [...root.querySelectorAll("[title], [aria-label]")].flatMap((item) => [item.getAttribute("title"), item.getAttribute("aria-label")]);
  return [root.textContent, ...marks].join("\n");
});

for (const locale of ["de", "ja"]) {
  test(`${locale}: no sentence of the backend is left in English on the pages everybody sees`, async ({ page, request }) => {
    const english = new Set<string>();
    page.on("response", async (response: Response) => {
      if (!response.url().includes("/api/")) return;
      sentences(await response.json().catch(() => null), english);
    });
    await mockWorkspace(page, { chatModels: true });
    await mockImageModels(page);
    await mockVideoModels(page);
    await openApp(page);
    await request.patch(`${API_BASE}/api/settings`, { headers, data: { locale } });
    await openApp(page);
    await expect(page.locator("html")).toHaveAttribute("lang", locale);

    const look = async (where: string) => {
      const text = await words(page);
      expect.soft([...english].filter((sentence) => text.includes(sentence)), `${locale} ${where}`).toEqual([]);
    };
    // A run of another window: Image Studio says which step it is on.
    const now = Date.now() / 1000;
    await page.route("**/api/images/progress", (route) => route.fulfill({
      json: { progress: {
        kind: "image", active: true, phase: "loading", message: "Loading FLUX.1-dev", say: { key: "loading", name: "FLUX.1-dev" }, step: 0,
        totalSteps: 0, startedAt: now, updatedAt: now, elapsedSeconds: 3, runLabel: "FLUX.1-dev", runId: "of-another-window",
        queue: { waiting: false, position: 0, agentAhead: false },
      } },
    }));
    await page.waitForLoadState("networkidle");
    await look("Dashboard");
    const nav = page.locator("aside.sidebar nav");
    for (const group of [0, 1, 2, 4]) { // Chat, Images, Video, Music and Audio
      const header = nav.locator(".nav-group-header").nth(group);
      if ((await header.getAttribute("aria-expanded")) !== "true") await header.click();
      const children = nav.locator(".nav-group.open .nav-child-button");
      for (let child = 0; child < await children.count(); child += 1) {
        await children.nth(child).click();
        await expect(page.locator("#main-content > p[role=status]")).toHaveCount(0);
        await page.waitForLoadState("networkidle");
        await look(`group ${group} tab ${child}`);
      }
    }
    expect(english, "the running picture was looked for").toContain("Loading FLUX.1-dev");
    // The check above says nothing when no sentence came: a page of models alone brings dozens.
    expect(english.size).toBeGreaterThan(20);
  });
}
