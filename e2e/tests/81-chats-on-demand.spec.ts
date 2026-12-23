import { test, expect } from "./fixtures";
import type { APIRequestContext, Page } from "@playwright/test";
import { API_BASE, TOKEN, goTo, openApp, openTab } from "./helpers";

// PF-5 and PF-12: the poll lists the chats without their messages, which are read when a chat opens; nothing is asked
// twice at the start or in one poll. The chats are real ones, saved by the run's own backend.

const headers = { Authorization: `Bearer ${TOKEN}` };
const ids: string[] = [];

async function saveChat(request: APIRequestContext, title: string, texts: string[]) {
  const { session } = await (await request.post(`${API_BASE}/api/chat/sessions`, { headers, data: { title } })).json();
  const messages = texts.map((text, n) => ({ id: `${session.id}-${n}`, role: n % 2 ? "assistant" : "user", text, metrics: null }));
  const saved = await request.patch(`${API_BASE}/api/chat/sessions/${session.id}`, { headers, data: { title, messages } });
  expect(saved.ok()).toBe(true);
  ids.push(session.id);
  return { id: session.id as string, messages };
}

function countRequests(page: Page) {
  const asked: string[] = [];
  page.on("request", (request) => {
    if (request.url().startsWith(API_BASE)) asked.push(`${request.method()} ${new URL(request.url()).pathname}`);
  });
  return (what: string) => asked.filter((entry) => entry === what).length;
}

const row = (page: Page, title: string) => page.locator(".session-row").filter({ hasText: title });
const bubbles = (page: Page) => page.locator(".message-bubble");

test.use({ viewport: { width: 1400, height: 900 } });

test.afterEach(async ({ request }) => {
  for (const id of ids.splice(0)) await request.delete(`${API_BASE}/api/chat/sessions/${id}`, { headers });
});

test("a chat's messages are read when it opens, found before that, and read again when they change", async ({ page, request }) => {
  await saveChat(request, "Night market", ["Which lantern is brightest?", "The paper one, by the gate."]);
  const boats = await saveChat(request, "Boat hire", ["What does a boat cost?", "About ninety a day."]);
  const asked = countRequests(page);
  const answers: string[] = [];
  page.on("response", async (response) => {
    if (response.url().endsWith("/api/workspace") && response.ok()) answers.push(await response.text().catch(() => ""));
  });

  await goTo(page, "Chat", "Chat");
  await expect(bubbles(page)).toHaveCount(2);
  await expect(bubbles(page).last()).toContainText("About ninety a day.");
  expect(answers.join("")).not.toContain("ninety");
  expect(answers.join("")).not.toContain("lantern");

  const search = page.getByRole("searchbox", { name: "Search threads" });
  await search.fill("PAPER ONE");
  await expect(page.locator(".session-row")).toHaveCount(1);
  await expect(row(page, "Night market")).toBeVisible();
  await search.fill("submarine");
  await expect(page.getByText("No threads match")).toBeVisible();
  await search.fill("");

  await row(page, "Night market").locator(".session-button").click();
  await expect(bubbles(page).first()).toContainText("Which lantern is brightest?");
  await row(page, "Boat hire").locator(".session-button").click();
  await expect(bubbles(page).last()).toContainText("About ninety a day.");
  const reads = asked(`GET /api/chat/sessions/${boats.id}`);

  // Another window of the app writes into the open chat.
  const polls = answers.length;
  await expect.poll(() => answers.length, { timeout: 20_000 }).toBeGreaterThan(polls + 1);
  expect(asked(`GET /api/chat/sessions/${boats.id}`), "not read again while it is the same").toBe(reads);
  expect(answers.at(-1)!.length).toBeLessThan(100_000);
  await request.patch(`${API_BASE}/api/chat/sessions/${boats.id}`, {
    headers, data: { messages: [...boats.messages, { id: "late", role: "user", text: "And for a week?", metrics: null }] },
  });
  await expect(bubbles(page)).toHaveCount(3, { timeout: 20_000 });
  await expect(bubbles(page).last()).toContainText("And for a week?");
});

test("nothing is asked twice at the start, nor the health in a poll", async ({ page }) => {
  const asked = countRequests(page);
  await page.route("**/api/video/runtime", async (route) => { // one that is not ready yet is asked for again
    const response = await route.fetch();
    await route.fulfill({ response, json: { ...(await response.json()), activeEngine: "diffusers" } });
  });
  await openApp(page);
  await expect.poll(() => asked("GET /api/workspace"), { timeout: 30_000 }).toBeGreaterThan(2);
  for (const path of ["runtime", "catalog", "outputs", "download/status", "mlx-runtime"]) {
    expect(asked(`GET /api/video/${path}`), path).toBe(1);
  }
  // One each at the start and in every poll; a poll may be under way.
  expect(asked("GET /api/health") - asked("GET /api/workspace")).toBeLessThanOrEqual(1);
});

test("a draft stays while another page is open", async ({ page }) => {
  await goTo(page, "Chat", "Chat");
  const box = page.locator(".composer textarea");
  await box.fill("Half a thought");
  await openTab(page, "Chat", "Compare");
  await openTab(page, "Chat", "Chat");
  await expect(box).toHaveValue("Half a thought");
});
