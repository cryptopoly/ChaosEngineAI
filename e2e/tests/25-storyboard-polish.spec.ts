import { writeFileSync } from "node:fs";
import path from "node:path";
import { deflateSync } from "node:zlib";
import { test, expect } from "./fixtures";
import type { APIRequestContext } from "@playwright/test";
import { API_BASE, RUN_HOME, TOKEN, goToProjects, openNewProjectDialog, openProject, openProjectTab, writeFixtureMedia } from "./helpers";

// Storyboard 0.10 screens that need no model: the Shots step with no chat model, the sample film (template and
// API), the take Compare dialog (from a shot's takes on Pictures), the Play film (rough cut) dialog and its keys, and the
// Cast tab's style card and how shots use it (the brand kit is gone). The run's backend has a fresh HOME, so no chat, image or video model is
// installed; the sample film brings its own stills and clips.

const headers = { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" };

interface Payload {
  project: { id: string; revision: number; name: string; shots: Array<{ id: string; activeTake: string | null }> };
}

async function api(request: APIRequestContext, url: string, data: unknown): Promise<Payload> {
  const response = await request.post(`${API_BASE}${url}`, { headers, data });
  expect(response.ok(), `${url} -> ${response.status()} ${await response.text()}`).toBeTruthy();
  return (await response.json()) as Payload;
}

/** The sample film copied in under ``name``, with a second take (an imported still) on its first shot. */
async function sampleWithTwoTakes(request: APIRequestContext, name: string): Promise<Payload> {
  let payload = await api(request, "/api/storyboard/sample", { name });
  const { still } = writeFixtureMedia();
  payload = await api(request, `/api/storyboard/projects/${payload.project.id}/ops`, {
    revision: payload.project.revision, op: "import_take", args: { shotId: payload.project.shots[0].id, still },
  });
  return payload;
}

/** A 48 x 32 PNG in three colour bands, so the style palette has colours to read. */
function bandsPng(): string {
  const bands = [[200, 120, 40], [240, 200, 120], [40, 90, 160]];
  const rows: number[] = [];
  for (let y = 0; y < 32; y++) {
    rows.push(0);
    for (let x = 0; x < 48; x++) rows.push(...bands[Math.floor((x * bands.length) / 48)]);
  }
  const crcTable = Array.from({ length: 256 }, (_, n) => {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    return c >>> 0;
  });
  const crc = (buf: Buffer) => {
    let c = 0xffffffff;
    for (const b of buf) c = crcTable[(c ^ b) & 0xff] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
  };
  const chunk = (kind: string, data: Buffer) => {
    const body = Buffer.concat([Buffer.from(kind, "ascii"), data]);
    const len = Buffer.alloc(4);
    len.writeUInt32BE(data.length);
    const sum = Buffer.alloc(4);
    sum.writeUInt32BE(crc(body));
    return Buffer.concat([len, body, sum]);
  };
  const head = Buffer.alloc(13);
  head.writeUInt32BE(48, 0);
  head.writeUInt32BE(32, 4);
  head.set([8, 2, 0, 0, 0], 8);
  const file = path.join(RUN_HOME, "e2e-bands.png");
  writeFileSync(file, Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk("IHDR", head),
    chunk("IDAT", deflateSync(Buffer.from(rows))), chunk("IEND", Buffer.alloc(0))]));
  return file;
}

test("Shots step with no chat model installed: the callout, and the writer waits for a brief and a model", async ({ page, request }) => {
  const created = await api(request, "/api/storyboard/projects", { name: "Plan without a model" });
  expect(created.project.shots).toHaveLength(0);
  await openProject(page, "Plan without a model", "Shots");
  const step = page.locator(".flow-shots");
  await expect(step.getByText(/No chat model is installed yet/)).toBeVisible();
  await expect(step.getByText(/No shots yet\. The writer can suggest them/)).toBeVisible();
  const suggest = step.getByRole("button", { name: /^Suggest shots/ });
  await expect(suggest).toBeDisabled(); // no brief yet
  await expect(step.getByText("Write a few words about the film on Overview first.")).toBeVisible();
  // A brief alone is not enough: the chat model is still missing, and the step still says so.
  await api(request, `/api/storyboard/projects/${created.project.id}/ops`, {
    revision: created.project.revision, op: "set_plan", args: { brief: "A calm advert for a tea shop · 京都の茶屋" },
  });
  await page.reload();
  await expect(page.locator(".flow-shots").getByText(/No chat model is installed yet/)).toBeVisible();
  await expect(page.locator(".flow-shots").getByText("Write a few words about the film on Overview first.")).toHaveCount(0);
});

test("the Sample film template copies a finished four-shot project", async ({ page }) => {
  await goToProjects(page);
  const dialog = await openNewProjectDialog(page);
  await dialog.getByRole("textbox").first().fill("Sample from template");
  await dialog.getByRole("radio", { name: /^Sample film/ }).click({ timeout: 5000 });
  await dialog.getByRole("button", { name: "Create" }).click();
  await expect(page.locator(".workspace-header").getByRole("heading", { name: "Sample from template" })).toBeVisible();
  await openProjectTab(page, "Pictures");
  await expect(page.locator("[data-shot-row]")).toHaveCount(4);
  await expect(page.getByText("4 of 4 shots have a picked picture.")).toBeVisible();
});

test("Compare takes: side by side, Use this one switches the take, Escape closes", async ({ page, request }) => {
  await sampleWithTwoTakes(request, "Compare check");
  await openProject(page, "Compare check", "Pictures");
  await page.locator("[data-shot-row]").first().getByRole("button", { name: "All pictures and clips (2)" }).click();
  const takes = page.getByRole("dialog", { name: /^Shot 1 · Variations/ });
  for (const tick of await takes.getByRole("checkbox").all()) await tick.check();
  await takes.getByRole("button", { name: "Compare the two ticked" }).click();
  const dialog = page.getByRole("dialog", { name: /Compare takes · Shot 1/ });
  await expect(dialog).toBeVisible();
  await expect(dialog.getByRole("table")).toBeVisible();
  const use = dialog.getByRole("button", { name: "Use this one" });
  await expect(use).toHaveCount(1); // the other side is the take in use
  await use.click();
  await expect(dialog.getByRole("status").or(dialog.getByText(/is now the shot's take/))).toContainText(/is now the shot's take/);
  await page.keyboard.press("Escape");
  await expect(dialog).toBeHidden();
});

test("Play film opens the rough cut; its keys work and Escape closes it", async ({ page, request }) => {
  const sample = await sampleWithTwoTakes(request, "Rough cut check");
  await api(request, `/api/storyboard/projects/${sample.project.id}/ops`, {
    revision: sample.project.revision, op: "add_caption", args: { start: 0.2, end: 1.6, text: "灯台が光る" },
  });
  await openProject(page, "Rough cut check", "Overview");
  const open = page.getByRole("button", { name: "Play film" }).first();
  await open.click();
  const dialog = page.getByRole("dialog", { name: "Rough cut" });
  await expect(dialog).toBeVisible();
  await expect(dialog).toContainText(/4 shots/);
  const captions = dialog.locator("button.rough-cut__cc");
  await expect(captions).toBeEnabled();
  const before = await captions.getAttribute("aria-pressed");
  await dialog.press("c");
  await expect(captions).not.toHaveAttribute("aria-pressed", before ?? "");
  const scrubber = dialog.getByRole("slider", { name: "Position in the film" });
  await dialog.press("End");
  await expect(scrubber).not.toHaveAttribute("aria-valuenow", "0");
  await dialog.press("Home");
  await expect(scrubber).toHaveAttribute("aria-valuenow", "0");
  await dialog.press("Escape");
  await expect(dialog).toBeHidden();
  await expect(open).toBeFocused();
});

test("Style: a style card with its palette and how shots use it, and no brand kit", async ({ page, request }) => {
  let payload = await api(request, "/api/storyboard/projects", { name: "Brand check" });
  writeFixtureMedia();
  payload = await api(request, `/api/storyboard/projects/${payload.project.id}/ops`, {
    revision: payload.project.revision, op: "add_reference", args: { kind: "style", name: "House look", images: [bandsPng()] },
  });
  await openProject(page, "Brand check", "Style");
  // The style's picture is in use (added before the step flow, so no made picture), with its colours under it.
  await expect(page.locator("[data-flow-step=style] [data-in-use]")).toBeVisible();
  await expect(page.getByRole("list", { name: "Colours read from the pictures" }).first().getByRole("button", { name: /^Remove colour #/ })).toHaveCount(3);
  await expect(page.getByRole("region", { name: "Brand kit" })).toHaveCount(0);
  await expect(page.getByRole("button", { name: /logo/i })).toHaveCount(0);
  const use = page.getByRole("group", { name: "How shots use the style" });
  const words = use.getByRole("radio", { name: /Always as words/ });
  await words.click();
  await expect(words).toBeChecked();
  await page.locator(".project-shell").getByRole("button", { name: "Undo" }).click();
  await expect(use.getByRole("radio", { name: /Automatic/ })).toBeChecked();
});
