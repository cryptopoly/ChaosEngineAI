import type { Page, Route } from "@playwright/test";

// What the catalogue says about this computer's memory, for the Music pages: the backend's own rows with a verdict of
// the test's choice, so a check does not depend on the computer it runs on. Nothing is installed or downloaded.

type Row = Record<string, unknown> & { id: string; name: string; kind?: string };
type Status = "fits" | "tight" | "wont-fit";

const FLASH = "ACE-Music/ACE-Music-V1-Flash";
const fit = (status: Status) =>
  ({ status, needGb: status === "wont-fit" ? 22 : 9, usableGb: status === "wont-fit" ? 12 : 36, headroomPct: status === "wont-fit" ? -83 : 75, reason: "", basis: "estimated" });
const best = (row: Row, job: string, tight = false) =>
  ({ job, pick: "best", id: row.id, name: row.name, reason: "", thin: false, tight, installed: Boolean(row.availableLocally), gated: false });

/** Song models get `songs` (ACE Music V1 Flash is the pick unless none fits), the small sound model always fits.
 * `installed` names the rows whose files are here. */
export async function mockMusicFit(page: Page, songs: Status, installed: string[] = []): Promise<void> {
  await page.route("**/api/music/catalog", async (route: Route) => {
    const response = await route.fetch();
    const body = await response.json();
    for (const family of body.families) {
      for (const row of family.variants as Row[]) {
        const sound = row.kind === "sound";
        const small = String(row.id).endsWith("stable-audio-open-small");
        row.availableLocally = installed.includes(row.id);
        row.fit = fit(sound ? (small ? "fits" : songs) : songs);
        row.advice = sound
          ? (small ? [best(row, "sound")] : [])
          : songs !== "wont-fit" && row.id === FLASH ? [best(row, "song", songs === "tight"), best(row, "instrumental", songs === "tight")] : [];
      }
    }
    await route.fulfill({ response, json: body });
  });
}

/** Which of the three packs are installed, and what the last install of one says. */
export async function mockPacks(page: Page, packs: { music?: boolean; ace?: boolean; sounds?: boolean } = {}): Promise<void> {
  await page.route("**/api/music/runtime", async (route: Route) => {
    const response = await route.fetch();
    const body = await response.json();
    const open = { unavailableReason: null, unavailableCode: null };
    Object.assign(body.runtime, open, { lane: "mlx", installed: Boolean(packs.music) });
    body.runtime.acemusic = { ...(body.runtime.acemusic ?? {}), ...open, lane: "mlx", installed: Boolean(packs.ace) };
    body.runtime.sound = { ...(body.runtime.sound ?? {}), ...open, lane: "mps", installed: Boolean(packs.sounds) };
    await route.fulfill({ response, json: body });
  });
}
