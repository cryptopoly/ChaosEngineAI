import { afterEach, describe, expect, it, vi } from "vitest";
import { deleteImageOutput, deleteVideoOutput } from ".";

/** A backend whose delete answers "not found" and whose list holds these. */
function backend(status: number, listed: string[] | null) {
  vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
    const answer = (code: number, body: unknown) => ({ ok: code < 400, status: code, json: async () => body, text: async () => "" }) as Response;
    if (url.endsWith("/api/auth/session")) return answer(200, { apiToken: "token" });
    if (init?.method === "DELETE") return answer(status, status < 400 ? { deleted: "a", outputs: [] } : { detail: "output 'a' not found." });
    return listed ? answer(200, { outputs: listed.map((artifactId) => ({ artifactId })) }) : answer(500, { detail: "no" });
  }));
}

afterEach(() => vi.unstubAllGlobals());

describe("deleting a picture or clip that another window has deleted", () => {
  it("is done when the list no longer has it", async () => {
    backend(404, ["b"]);
    await expect(deleteImageOutput("a")).resolves.toEqual({ deleted: "a" });
    await expect(deleteVideoOutput("a")).resolves.toEqual({ deleted: "a", outputs: [{ artifactId: "b" }] });
  });

  it("is an error while the list still has it, or cannot be read", async () => {
    for (const listed of [["a", "b"], null]) {
      backend(404, listed);
      await expect(deleteImageOutput("a")).rejects.toThrow("output 'a' not found.");
      await expect(deleteVideoOutput("a")).rejects.toThrow("output 'a' not found.");
    }
  });
});
