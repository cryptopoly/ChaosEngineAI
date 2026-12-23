import type { APIRequestContext } from "@playwright/test";
import { expect, test } from "./fixtures";
import { API_BASE, TOKEN, seedProject as seed } from "./helpers";

/**
 * `seedProject` for a spec that leaves nothing behind (B1632): the specs of a run share one backend, and each project
 * is deleted again when its test ends. Call `deleteSeededProjects()` once at the top of the spec.
 */
const seeded: string[] = [];

export async function seedProject(request: APIRequestContext, opts: Parameters<typeof seed>[1]): ReturnType<typeof seed> {
  const project = await seed(request, opts);
  seeded.push(project.id);
  return project;
}

export function deleteSeededProjects(): void {
  test.afterEach(async ({ request }) => {
    const headers = { Authorization: `Bearer ${TOKEN}` };
    for (const id of seeded.splice(0)) {
      // The page may still save the step it is on, which gives the project a new revision: then once more.
      await expect.poll(async () => {
        const listed = await request.get(`${API_BASE}/api/storyboard/projects`, { headers });
        const { projects } = (await listed.json()) as { projects: Array<{ id: string; revision: number }> };
        const project = projects.find((row) => row.id === id);
        if (!project) return "gone";
        await request.delete(`${API_BASE}/api/storyboard/projects/${id}?revision=${project.revision}`, { headers });
        return "there";
      }, { message: `the seeded project ${id} is deleted` }).toBe("gone");
    }
  });
}
