/** Style and Cast make their pictures with the film's own model: when it is probably too large they say so, and the
 * person's "Run anyway" goes with that model at that size only. */
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
const sent = vi.hoisted(() => ({ bodies: [] as Record<string, unknown>[], price: {} as Record<string, unknown> }));
vi.mock("../../../../../api", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../../../../../api")>()),
  requestStoryboardCandidates: async (_id: string, body: Record<string, unknown>) => {
    sent.bodies.push(body);
    return { job: { id: "cj_1", refId: "r_a", state: "done", made: [] } };
  },
}));
vi.mock("../candidatesApi", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../candidatesApi")>()),
  listCandidateJobs: async () => [],
  priceCandidates: async () => ({ ...sent.price }),
}));

import { mountHook } from "../../../__tests__/hookRunner";
import type { UseStoryboardResult } from "../../../useStoryboard";
import { CandidateModelNote } from "../../../WaitingModelHelp";
import { useCandidateJob } from "../useCandidateJob";

const settle = () => new Promise((done) => setTimeout(done, 0));
const LARGE = { model: "big", modelName: "FLUX.1 Dev", width: 768, height: 1344, tooLarge: { needGb: 24, usableGb: 12 } };
const NAMED = { kind: "image", model: "big", width: 768, height: 1344 };
const story = { reload: async () => undefined } as unknown as UseStoryboardResult;

afterEach(() => {
  sent.bodies = [];
});

async function open(price: Record<string, unknown>) {
  sent.price = price;
  let count = 4;
  const hook = mountHook(() => useCandidateJob(story, "p1", "r_a", count));
  await settle();
  return { unmount: hook.unmount, job: () => hook.now, priced: async (next: Record<string, unknown>) => {
    sent.price = next;
    count += 1;
    hook.rerender();
    await settle();
  } };
}

describe("Run anyway on Style and Cast", () => {
  it("warns with the figures and sends the yes with what it names", async () => {
    const { job, unmount } = await open(LARGE);
    const note = () => renderToStaticMarkup(<CandidateModelNote job={job()} />);
    expect(note()).toContain("FLUX.1 Dev: This model needs about 24 GB");
    expect(note()).not.toContain("checked");
    await job().start(4, "an elf");
    expect(sent.bodies[0]).not.toHaveProperty("runAnyway");
    job().runAnyway.accept(true);
    await settle();
    expect(note()).toContain("checked");
    await job().start(4, "an elf");
    expect(sent.bodies[1]?.runAnyway).toEqual(NAMED);
    unmount();
  });

  it("asks again for another model or size, and says nothing for one that fits", async () => {
    const { job, priced, unmount } = await open(LARGE);
    job().runAnyway.accept(true);
    await settle();
    await priced({ ...LARGE, width: 1024, height: 1024 });
    expect(job().runAnyway.accepted).toBe(false);
    await priced({ ...LARGE, tooLarge: null });
    expect(job().runAnyway.accepted).toBe(false);
    expect(renderToStaticMarkup(<CandidateModelNote job={job()} />)).toBe("");
    await job().start(4, "an elf");
    expect(sent.bodies[0]).not.toHaveProperty("runAnyway");
    unmount();
  });
});
