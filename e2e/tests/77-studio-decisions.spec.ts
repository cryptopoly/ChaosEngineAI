import { test, expect } from "./fixtures";
import { mkdirSync } from "node:fs";
import path from "node:path";
import type { Page } from "@playwright/test";
import { API_BASE, TOKEN, openProject, openProjectTab, seedProject } from "./helpers";

// Owner decision D0290 (2026-12-21) on the Studio UX review: Overview is the one place for the film's settings and
// Project settings keeps rename plus a link there (STUDIO-6); the Timeline has one play control, the transport's, with
// Render preview secondary and the monitor growing into the free column until a clip is selected (STUDIO-13); the
// Overview step reads Done only once the brief has words (STUDIO-20).

const headers = { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" };
// After shots go to the hub when E2E_SHOTS_DIR is set; otherwise nowhere.
const shotsDir = process.env.E2E_SHOTS_DIR;

async function shoot(page: Page, name: string): Promise<void> {
  if (!shotsDir) return;
  mkdirSync(shotsDir, { recursive: true });
  await page.screenshot({ path: path.join(shotsDir, `${name}.png`), fullPage: false });
}

const rail = (page: Page) => page.getByRole("tablist", { name: "Project" });

test.use({ viewport: { width: 1400, height: 920 }, colorScheme: "dark" });

test("STUDIO-6: Project settings holds the name and a link to Overview, nothing else", async ({ page, request }) => {
  const project = await seedProject(request, { name: "Decision Settings Film", shots: 1 });
  await openProject(page, project.name, "Pictures");
  const button = page.locator(".project-settings__button");
  await button.click();
  const popover = page.getByRole("dialog", { name: "Project settings" });
  await expect(popover.getByRole("textbox", { name: "Project name" })).toBeVisible();
  // No second copy of the format and the models: those are edited on Overview only.
  await expect(popover).not.toContainText("image model");
  await expect(popover.getByRole("radio")).toHaveCount(0);
  await expect(popover.getByRole("combobox")).toHaveCount(0);
  await expect(popover.getByRole("button")).toHaveCount(1);
  await shoot(page, "after-studio-6-project-settings");
  await popover.getByRole("button", { name: "Film settings on Overview" }).click();
  await expect(popover).toHaveCount(0);
  await expect(page.locator("#project-panel-overview")).toBeVisible();
  await expect(rail(page).getByRole("tab", { name: /^Overview/ })).toHaveAttribute("aria-selected", "true");
  await expect(page.getByRole("region", { name: "Your film" })).toBeVisible();
});

test("STUDIO-13: the Timeline has one play control and the monitor fills the free column", async ({ page, request }) => {
  const project = await seedProject(request, { name: "Decision Timeline Film", shots: 2, takes: 1, prompt: "a gate in fog" });
  await openProject(page, project.name, "Timeline");
  const panel = page.locator("#project-panel-timeline");
  await expect(panel.locator(".timeline")).toBeVisible();
  // One play: the transport's. No Play film beside Render preview, which is a secondary button.
  await expect(panel.getByRole("button", { name: "Play film" })).toHaveCount(0);
  const renderButton = panel.getByRole("button", { name: "Render preview" });
  await expect(renderButton).toHaveClass(/secondary-button/);
  await expect(panel.locator(".mixer__stage-actions .primary-button")).toHaveCount(0);
  await expect(panel.locator(".transport").getByRole("button", { name: /^Play/ })).toHaveCount(1);
  // Nothing selected: no inspector column, the monitor is taller than the old 300 px and a hint says how to edit.
  await expect(panel.locator(".mixer__inspector")).toHaveCount(0);
  await expect(panel.getByText("Select a clip on the timeline to edit its sound.")).toBeVisible();
  const wide = (await panel.locator(".mixer__stage").boundingBox())!;
  expect(wide.height).toBeGreaterThan(320);
  await shoot(page, "after-studio-13-timeline");
  // Selecting a clip brings the inspector back beside the monitor.
  await panel.locator(".timeline__clip").first().click();
  await expect(panel.locator(".mixer__inspector")).toBeVisible();
  await expect(panel.getByText("Select a clip on the timeline to edit its sound.")).toHaveCount(0);
  await shoot(page, "after-studio-13-timeline-selected");
});

test("STUDIO-20: Overview reads Done only once the brief has words", async ({ page, request }) => {
  const project = await seedProject(request, { name: "Decision Brief Film", shots: 2, prompt: "a lighthouse" });
  await openProject(page, project.name, "Overview");
  const overview = rail(page).getByRole("tab", { name: /^Overview/ });
  await expect(overview).toContainText("No brief yet");
  await expect(overview).not.toHaveClass(/stage-rail__step--done/);
  // The work has moved on, so Overview is not the current step.
  await expect(overview).not.toHaveAttribute("aria-current", "step");
  await shoot(page, "after-studio-20-no-brief");

  const current = await (await request.get(`${API_BASE}/api/storyboard/projects/${project.id}`, { headers })).json();
  const response = await request.post(`${API_BASE}/api/storyboard/projects/${project.id}/ops`, {
    headers, data: { revision: current.project.revision, op: "set_plan", args: { brief: "A keeper lights the lamp." } },
  });
  expect(response.ok()).toBeTruthy();
  await page.reload();
  await openProject(page, project.name);
  await openProjectTab(page, "Overview");
  await expect(overview).toHaveClass(/stage-rail__step--done/);
  await expect(overview).not.toContainText("No brief yet");
  await shoot(page, "after-studio-20-brief");
});
