import type { APIRequestContext, Page, Route } from "@playwright/test";
import { test, expect } from "./fixtures";
import { API_BASE, TOKEN, openProject, openProjectTab } from "./helpers";
import { loadFilm, mockVariationRuns, op, sampleFilm, type Film } from "./variationsMocks";

// Lines said in the clip (D0260). Iris is in every shot of the sample film and has a line on shot 1, so the clip says
// it: Cast asks how she sounds in the clips and saves the words on her, Timeline's Voice card counts the line as said
// in the clips (a clip made before D0260 says nothing, so its lines stay with a voice). No clip is made here, so the clip's speech check is stood in for: shot 1's clip in use is answered as
// made to say the line and heard saying it, or "Thank you." (the project and guide reads are changed in flight), and Clips shows the warning with
// "Speak it with a voice instead" (the backend's own op, read back) and "Remake clip" (the batch is stood in for).

const headers = { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" };
const LINE = "You came back.";

async function seed(request: APIRequestContext, name: string): Promise<{ film: Film; iris: string; line: string }> {
  let film = await sampleFilm(request, name);
  film = await op(request, film, "add_reference", { kind: "character", name: "Iris", description: "a woman in her seventies", inEveryShot: true });
  const iris = (film as unknown as { references: { characters: Array<{ id: string }> } }).references.characters.at(-1)!.id;
  film = await op(request, film, "set_lines", { shotId: film.shots[0].id, lines: [{ speaker: "Iris", text: LINE }, { speaker: "", text: "The kettle sang." }] });
  const line = (film.shots[0] as unknown as { lines: Array<{ id: string }> }).lines[0].id;
  return { film, iris, line };
}

/** Answer every read of the project and its guide, and every op, as if shot 1's clip was made to say Iris's line, heard right or
 * (`heard` other than the line) wrong. */
async function saidInClip(page: Page, film: Film, line: string, heard: string, moved = false): Promise<void> {
  const ok = heard === LINE;
  const base = `${API_BASE}/api/storyboard/projects/${film.id}`;
  const patch = (body: Record<string, unknown>) => {
    const project = body.project as { shots: Array<{ id: string; activeTake: string; lines: Array<{ id: string; useVoice?: boolean }>; takes: Array<Record<string, unknown>> }> } | undefined;
    const shot = project?.shots[0];
    const said = shot?.lines.find((l) => l.id === line);
    // `moved`: the clip was made to say the line before it moved to a voice, so its take still records it.
    if (shot && said && (moved || !said.useVoice)) {
      const take = shot.takes.find((t) => t.id === shot.activeTake);
      if (take) take.speech = { lines: [{ id: line, text: LINE }], heard, wordError: ok ? 0 : 100, ok, spans: [[0.5, 1.2]], tries: 2 };
      const guide = body.guide as Record<string, unknown> | undefined;
      if (guide) guide.unheard = ok ? [] : [shot.id];
    }
    if (!shot && body.guide) (body.guide as Record<string, unknown>).unheard = [];
    return body;
  };
  // The project as read, and as every op answers it (the screens take the op's answer as the project).
  for (const url of [base, `${base}/guide`, `${base}/ops`]) {
    await page.route(url, async (route: Route) => {
      if (route.request().method() !== (url.endsWith("/ops") ? "POST" : "GET")) return route.continue();
      const response = await route.fetch();
      if (!response.ok()) return route.fulfill({ response });
      await route.fulfill({ response, json: patch((await response.json()) as Record<string, unknown>) });
    });
  }
}

test.describe("Lines said in the clip", () => {
  test("Cast: how a character sounds in the clips is saved on them; Timeline counts the line said in the clip", async ({ page, request }) => {
    const { film, iris, line } = await seed(request, "Lines In Clip Film");
    await saidInClip(page, film, line, LINE);
    await openProject(page, film.name, "Cast");
    const words = page.getByRole("textbox", { name: "How Iris sounds in the clips" });
    await expect(words).toBeVisible();
    await expect(words).toHaveAttribute("placeholder", /^Automatic: read from the look/);
    await words.fill("an elderly woman's voice, warm and low,   a Scottish accent");
    await words.blur();
    await expect.poll(async () => {
      const latest = (await loadFilm(request, film.id)) as unknown as { references: { characters: Array<{ id: string; voiceDescription?: string | null }> } };
      return latest.references.characters.find((c) => c.id === iris)?.voiceDescription;
    }).toBe("an elderly woman's voice, warm and low, a Scottish accent");

    await openProjectTab(page, "Timeline");
    await expect(page.getByTestId("lines-in-clip")).toContainText("1 line is said in the clips by the people in the picture");
    await expect(page.getByTestId("spoken-lines-card")).toContainText("1 line to speak.");
  });

  test("Clips: a clip heard not to say its line warns, with Speak it with a voice instead and Remake clip; Export lists it", async ({ page, request }) => {
    const { film, line } = await seed(request, "Lines Heard Wrong Film");
    const runs = await mockVariationRuns(page, film);
    await saidInClip(page, film, line, "Thank you.");
    await openProject(page, film.name, "Export");
    await expect(page.getByText(/Shot 1 may not say its lines: the clip was made twice/)).toBeVisible();

    // Iris joined every shot after the clips were made, so the step names them stale ("Clips4 stale").
    await page.getByRole("tablist", { name: "Project" }).getByRole("tab", { name: /^Clips/ }).click();
    const note = page.getByTestId(`clip-lines-${film.shots[0].id}`);
    await expect(note).toContainText("This clip may not say its line. It was heard as: \"Thank you.\"");
    await note.getByRole("button", { name: "Remake clip" }).click();
    await expect.poll(() => runs.starts.length).toBe(1);
    expect(runs.starts[0]).toMatchObject({ what: "redo-clip", shotIds: [film.shots[0].id] });

    await note.getByRole("button", { name: "Speak it with a voice instead" }).click();
    await expect.poll(async () => {
      const latest = (await loadFilm(request, film.id)) as unknown as { shots: Array<{ lines: Array<{ id: string; useVoice?: boolean }> }> };
      return latest.shots[0].lines.find((l) => l.id === line)?.useVoice;
    }).toBe(true);
    await expect(note).toHaveCount(0);
  });

  test("Cast: no voice here fits Iris, so the card says so and Keep her lines in the clip moves her line back (bug N)", async ({ page, request }) => {
    const seeded = await seed(request, "Voice No Fit Film");
    const { iris, line } = seeded;
    const film = await op(request, seeded.film, "line_voice", { shotId: seeded.film.shots[0].id, lineIds: [line], useVoice: true });
    await saidInClip(page, film, line, "Thank you.", true);
    // The voice list is this machine's, so the lines state is answered as if none here fits an old woman.
    await page.route(`${API_BASE}/api/storyboard/projects/${film.id}/lines`, async (route: Route) => {
      if (route.request().method() !== "GET") return route.continue();
      const response = await route.fetch();
      const body = (await response.json()) as Record<string, unknown>;
      await route.fulfill({ response, json: { ...body, noFit: [{ refId: iris, gender: "female", age: "old" }] } });
    });
    await openProject(page, film.name, "Cast");
    const note = page.getByTestId("voice-no-fit");
    await expect(note).toContainText("No voice here sounds like Iris (an older woman)");
    await note.getByRole("button", { name: "Keep Iris's lines in the clip" }).click();
    await expect.poll(async () => {
      const latest = (await loadFilm(request, film.id)) as unknown as { shots: Array<{ lines: Array<{ id: string; useVoice?: boolean }> }> };
      return latest.shots[0].lines.find((l) => l.id === line)?.useVoice;
    }).toBe(false);
    await expect(note.getByRole("button", { name: "Keep Iris's lines in the clip" })).toHaveCount(0);
  });
});
