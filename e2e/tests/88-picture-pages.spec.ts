import type { Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { answerAppConfirm, goTo } from "./helpers";
import { clip, image, mockImageGallery, mockImageModels, mockVideoGallery, picture } from "./libraryMocks";

// The picture and clip pages before v0.10.0: nothing is lost at one click, and a picture is shown whole.
// Pictures, clips and answers are the test's own; nothing is loaded, made or deleted.

test.setTimeout(120_000);
test.use({ viewport: { width: 1400, height: 920 } });

const RUNTIME = {
  activeEngine: "diffusers", realGenerationAvailable: true, message: "ready", device: null, expectedDevice: "cuda", missingDependencies: [], deviceMemoryGb: 24,
};

const SHAPES: Array<[number, number]> = [[320, 320], [480, 270], [270, 480], [630, 270], [300, 400]];

const pictures = (count = 5) => Array.from({ length: count }, (_, index) => {
  const [width, height] = SHAPES[index % SHAPES.length];
  return { ...image(index), prompt: `picture ${index}`, width: width * 4, height: height * 4, previewUrl: picture(index, width, height) };
});

/** How far each picture or clip sticks out of its card's frame, in pixels. */
const outside = (page: Page) =>
  page.locator(".gallery-card__preview").evaluateAll((frames) => frames.map((frame) => {
    const media = frame.querySelector("img, video");
    if (!media) return null;
    const outer = frame.getBoundingClientRect();
    const inner = media.getBoundingClientRect();
    return Math.round(Math.max(outer.top - inner.top, inner.bottom - outer.bottom, outer.left - inner.left, inner.right - outer.right));
  }));

test("a gallery card shows the whole picture or clip, whatever its shape, in Grid and in List (IMG-06)", async ({ page }) => {
  await mockImageGallery(page, pictures());
  await goTo(page, "Images", "Gallery");
  const cards = page.locator(".image-output-card");
  await expect(cards).toHaveCount(5);
  expect(await outside(page)).toEqual([0, 0, 0, 0, 0]);
  await page.getByRole("button", { name: "List", exact: true }).click();
  expect(await outside(page)).toEqual([0, 0, 0, 0, 0]);
  expect(await cards.locator("img").evaluateAll((all) => all.map((img) => getComputedStyle(img).objectFit))).toEqual(Array(5).fill("contain"));
});

test("a clip's poster frame is whole in its card, and Expand shows it large (IMG-06)", async ({ page }) => {
  await mockVideoGallery(page, [clip(0), clip(1), clip(2)]);
  await page.route("**/api/video/outputs/*/poster", (route) => {
    const [width, height] = SHAPES[Number(/clip-(\d+)/.exec(route.request().url())![1]) + 1];
    return route.fulfill({ contentType: "image/svg+xml", body: Buffer.from(picture(1, width, height).split(",")[1], "base64") });
  });
  // The files never come: the posters are what is looked at.
  await page.route("**/api/video/outputs/*/file", () => undefined);
  await goTo(page, "Video", "Gallery");
  await expect(page.locator(".gallery-card__preview img")).toHaveCount(3);
  expect(await outside(page)).toEqual([0, 0, 0]);
  await page.getByRole("button", { name: "List", exact: true }).click();
  expect(await outside(page)).toEqual([0, 0, 0]);
  await page.locator(".video-output-card").nth(1).getByRole("button", { name: "Expand" }).click();
  await expect(page.locator(".gallery-card__preview img")).toHaveCount(1);
  expect(await outside(page)).toEqual([0]);
  expect((await page.locator(".gallery-card__preview img").boundingBox())!.height).toBeGreaterThan(300);
});

const chooseDelete = async (card: ReturnType<Page["locator"]>) => {
  await card.getByRole("button", { name: "More actions" }).click();
  await card.getByRole("menuitem", { name: "Delete" }).click();
};

test("Delete in the Image Gallery asks first, and the next card gets the keyboard (IMG-05)", async ({ page }) => {
  const deleted: string[] = [];
  await mockImageGallery(page, pictures(3));
  await page.route("**/api/images/outputs/img-*", (route) => {
    if (route.request().method() !== "DELETE") return route.fallback();
    deleted.push(route.request().url().split("/").pop()!);
    return route.fulfill({ json: { deleted: deleted[deleted.length - 1] } });
  });
  await goTo(page, "Images", "Gallery");
  const cards = page.locator(".image-output-card");
  await expect(cards).toHaveCount(3);

  await chooseDelete(cards.nth(1));
  expect(await answerAppConfirm(page, false)).toBe("Delete this image and its file? This cannot be undone.");
  await expect(cards).toHaveCount(3);
  await expect(cards.nth(1).getByRole("button", { name: "More actions" })).toBeFocused();
  expect(deleted).toEqual([]);

  await chooseDelete(cards.nth(1));
  await answerAppConfirm(page, true);
  await expect(cards).toHaveCount(2);
  expect(deleted).toEqual(["img-1"]);
  await expect(cards.nth(1)).toContainText("picture 2");
  await expect(cards.nth(1).getByRole("button", { name: "More actions" })).toBeFocused();
  // The last one of the list: the one before it. Then the empty gallery's button.
  await chooseDelete(cards.nth(1));
  await answerAppConfirm(page, true);
  await expect(cards).toHaveCount(1);
  await expect(cards.first().getByRole("button", { name: "More actions" })).toBeFocused();
  await chooseDelete(cards.first());
  await answerAppConfirm(page, true);
  await expect(page.locator(".gallery-page .empty-state").getByRole("button", { name: "Open Studio" })).toBeFocused();
});

test("Delete in the Image Studio's menu asks with the same words (IMG-05)", async ({ page }) => {
  let deletes = 0;
  await mockImageGallery(page, pictures(2));
  await page.route("**/api/images/outputs/img-*", (route) => {
    if (route.request().method() !== "DELETE") return route.fallback();
    deletes += 1;
    return route.fulfill({ json: { deleted: "img-0" } });
  });
  await goTo(page, "Images", "Studio");
  const result = page.locator(".studio-result");
  await expect(result.locator(".studio-result__caption")).toContainText("picture 0");
  await chooseDelete(result);
  expect(await answerAppConfirm(page, false)).toBe("Delete this image and its file? This cannot be undone.");
  expect(deletes).toBe(0);
  await chooseDelete(result);
  await answerAppConfirm(page, true);
  await expect(result.locator(".studio-result__caption")).toContainText("picture 1");
  await expect(result.getByRole("button", { name: "More actions" })).toBeFocused();
});

test("Delete in the Video Gallery asks first, also for a clip shown large (IMG-05)", async ({ page }) => {
  let clips = [clip(0), clip(1), clip(2)];
  await mockVideoGallery(page, clips);
  await page.route("**/api/video/outputs/clip-*", (route) => {
    if (route.request().method() !== "DELETE") return route.fallback();
    const id = route.request().url().split("/").pop()!;
    clips = clips.filter((item) => item.artifactId !== id);
    return route.fulfill({ json: { deleted: id, outputs: clips } });
  });
  await goTo(page, "Video", "Gallery");
  const cards = page.locator(".video-output-card");
  await expect(cards).toHaveCount(3);
  await cards.nth(1).getByRole("button", { name: "Expand" }).click();
  await expect(cards).toHaveCount(1);
  await chooseDelete(cards.first());
  expect(await answerAppConfirm(page, false)).toBe("Delete this clip and its file? This cannot be undone.");
  expect(clips).toHaveLength(3);
  await chooseDelete(cards.first());
  await answerAppConfirm(page, true);
  await expect(cards).toHaveCount(2);
  // The clip that followed it, now second.
  await expect(cards.nth(1).getByRole("button", { name: "More actions" })).toBeFocused();
});

test("Delete in the result dialog asks too, with several pictures of one run (IMG-05)", async ({ page }) => {
  const made = pictures(3);
  const deleted: string[] = [];
  await mockImageGallery(page, []);
  await mockImageModels(page, 3);
  await page.route("**/api/images/runtime", (route) => route.fulfill({ json: { runtime: RUNTIME } }));
  await page.route("**/api/images/generate", (route) => route.fulfill({ json: { artifacts: made, outputs: made, runtime: RUNTIME } }));
  await page.route("**/api/images/outputs/img-*", (route) => {
    if (route.request().method() !== "DELETE") return route.fallback();
    deleted.push(route.request().url().split("/").pop()!);
    return route.fulfill({ json: { deleted: deleted[deleted.length - 1] } });
  });
  await goTo(page, "Images", "Studio");
  await page.getByRole("textbox", { name: "Prompt", exact: true }).fill("three pictures");
  await page.locator(".run-estimate__action button.primary-button").click();
  const dialog = page.locator(".image-result-modal");
  const remove = dialog.getByRole("button", { name: "Delete", exact: true });
  await remove.click();
  expect(await answerAppConfirm(page, false)).toBe("Delete this image and its file? This cannot be undone.");
  expect(deleted).toEqual([]);
  await remove.click();
  await answerAppConfirm(page, true);
  await expect.poll(() => deleted).toEqual(["img-0"]);
  // The dialog stays with the other two.
  await expect(remove).toBeVisible();
  await remove.click();
  await answerAppConfirm(page, true);
  await expect.poll(() => deleted.length).toBe(2);
  await expect(remove).toBeVisible();
});

test("the Runtime filter knows every engine, and a large count has its thousands mark (IMG-15)", async ({ page }) => {
  const engines = [
    { runtimeLabel: "Diffusers (cuda)", runtimeNote: null },
    { runtimeLabel: "stable-diffusion.cpp", runtimeNote: "Generated via sd.cpp subprocess (flux1-schnell-Q4_K.gguf)." },
    { runtimeLabel: "mflux", runtimeNote: "Only 1 of 2 pictures were made: The engine stopped. · MLX native (z-image, mflux 1)" },
  ];
  await mockImageGallery(page, Array.from({ length: 1206 }, (_, index) => ({ ...image(index), ...engines[index % 3] })));
  await goTo(page, "Images", "Gallery");
  await expect(page.getByText("1,206 of 1,206 saved outputs")).toBeVisible();
  await page.getByRole("button", { name: /^Filters/ }).click();
  const runtime = page.getByRole("combobox", { name: "Runtime" });
  await expect(runtime.locator("option")).toHaveText(["All runtimes", "Real engine (1,206)", "Placeholder", "With notes (402)"]);
  await runtime.selectOption("warning");
  await expect(page.getByText("402 of 1,206 saved outputs")).toBeVisible();
});

test("Details of a model without its engine says so, not that it is ready (IMG-18)", async ({ page }) => {
  const gap = { engine: "mflux", name: "mflux", installable: true, noBuild: false, downloadGb: 1.3, message: "" };
  await mockImageGallery(page, []);
  await page.route("**/api/images/catalog", async (route) => {
    const response = await route.fetch();
    const body = await response.json();
    const row = body.families.flatMap((family: { variants: Array<Record<string, unknown>> }) => family.variants)[0];
    body.families = [{ ...body.families[0], variants: [{ ...row, availableLocally: true, hasLocalData: true, engine: "mflux", engineMissing: gap }] }];
    body.latest = [];
    await route.fulfill({ response, json: body });
  });
  await page.route("**/api/images/runtime", (route) => route.fulfill({ json: { runtime: RUNTIME } }));
  await goTo(page, "Images", "Studio");
  await page.locator(".image-studio__model").getByRole("button", { name: "Details" }).click();
  const details = page.getByRole("dialog");
  await expect(details).toContainText("This model runs on the mflux engine");
  await expect(details).not.toContainText(/Real local generation|Loads on first generate|installed locally but not loaded/);
  await expect(details.locator(".badge", { hasText: /^Installed$/i })).toHaveCount(0);
});
