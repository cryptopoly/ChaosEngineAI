import { test, expect } from "./fixtures";
import type { APIRequestContext } from "@playwright/test";
import { API_BASE, TOKEN, openProject, seedProject } from "./helpers";

// Studio UX review fixes (2026-12-21): a control that is off says why in visible text, not only in a tooltip
// (STUDIO-1), and Cmd/Ctrl+Z undoes the project's last change while the project is open, but never while a text
// field has the keys (STUDIO-14).

const headers = { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" };

async function shotCount(request: APIRequestContext, id: string): Promise<number> {
  const response = await request.get(`${API_BASE}/api/storyboard/projects/${id}`, { headers });
  return ((await response.json()).project.shots as unknown[]).length;
}

test.use({ viewport: { width: 1400, height: 920 } });

test("STUDIO-1: Do the rest for me is off with its reason in text beside it", async ({ page, request }) => {
  const project = await seedProject(request, { name: "UX Off Reason" });
  await openProject(page, project.name, "Overview");
  const button = page.getByRole("button", { name: "Do the rest for me" });
  await expect(button).toBeDisabled();
  const why = page.getByTestId("do-the-rest-why");
  await expect(why).toBeVisible();
  await expect(why).toHaveText("Write the brief first");
  await expect(button).toHaveAttribute("aria-describedby", (await why.getAttribute("id")) ?? "missing");
});

test("STUDIO-14: Cmd/Ctrl+Z undoes the last change in a project, but not while a text field has the keys", async ({ page, request }) => {
  const project = await seedProject(request, { name: "UX Undo Keys", shots: 2 });
  await openProject(page, project.name, "Overview");
  expect(await shotCount(request, project.id)).toBe(2);
  // The Undo button names what it undoes.
  await expect(page.getByRole("button", { name: "Undo" })).toHaveAttribute("title", "Undo: add a shot");

  // In a text field the key is the field's own: the project is untouched.
  const brief = page.getByRole("region", { name: "Your film" }).getByRole("textbox").first();
  await brief.focus();
  await page.keyboard.press("ControlOrMeta+z");
  await page.waitForTimeout(500);
  expect(await shotCount(request, project.id)).toBe(2);

  // Outside a field it undoes the project's last change, and Shift redoes it.
  await page.locator(".project-shell h3").first().click();
  await page.keyboard.press("ControlOrMeta+z");
  await expect.poll(() => shotCount(request, project.id)).toBe(1);
  await page.keyboard.press("ControlOrMeta+Shift+z");
  await expect.poll(() => shotCount(request, project.id)).toBe(2);
});
