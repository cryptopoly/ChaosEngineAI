import { describe, expect, it } from "vitest";
import fixture from "../../../../tests/fixtures/brief_length_cases.json";
import { startProject } from "../briefHints";
import { briefSeconds } from "../briefLength";
import { shotSuggestion } from "../planLogic";

describe("the length a brief names (FE-3)", () => {
  it.each([...fixture.cases, ...fixture.languages, ...fixture.compound])("reads $seconds from '$brief' as the backend does", ({ brief, seconds }) => {
    expect(briefSeconds(brief)).toBe(seconds);
  });

  it("gives Start and Overview's suggestion the same length", () => {
    for (const brief of ["Ein 45 Sekunden Werbespot", "30秒の広告", "Un anuncio de 30 segundos", "It opens with a 3 second shot. 90 seconds long.", "A 10 second teaser"]) {
      const suggestion = shotSuggestion(brief, null);
      expect(suggestion?.source).toBe("brief");
      expect(startProject(brief).plan.filmSeconds).toBe(suggestion?.seconds);
    }
  });

  it("leaves a length the plan cannot take to the person", () => {
    expect(startProject("A 23 minute film about bees").plan.filmSeconds).toBeUndefined();
    expect(shotSuggestion("A 23 minute film about bees", null)?.source).toBe("typical");
    expect(startProject("A 4 s sting with a bell").plan.filmSeconds).toBeUndefined();
  });
});
