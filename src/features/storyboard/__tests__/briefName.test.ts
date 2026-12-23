import { describe, expect, it } from "vitest";
import cases from "../../../../tests/fixtures/brief_name_cases.json";
import { briefName, givenTitle, isDescription, NAME_MAX } from "../briefName";

describe("names from the shared cases (ST-15, the backend reads the same file)", () => {
  it.each(cases.briefs.map((c) => [c.lang, c.brief, c] as const))("%s: %s", (_lang, _brief, c) => {
    expect(briefName(c.brief)).toBe(c.name);
    expect(isDescription(c.name)).toBe(c.description);
  });

  it("knows a description from a title", () => {
    expect(cases.descriptions.filter((name) => !isDescription(name))).toEqual([]);
    expect(cases.titles.filter((name) => isDescription(name))).toEqual([]);
  });

  it.each(cases.given)("the title given in '$brief' is $title", ({ brief, title }) => {
    expect(givenTitle(brief)).toBe(title);
  });
});

describe("the project's name from the brief", () => {
  it("takes the first text in quotes", () => {
    expect(briefName('A trailer called "The Greatest Movie" with a tense score and a "second" title')).toBe("The Greatest Movie");
    expect(briefName("Make “Harbour at Dawn”, three slow shots")).toBe("Harbour at Dawn");
    expect(briefName("Un film «Le Phare» en trois plans")).toBe("Le Phare");
    expect(briefName("A short film, 'Tea Shop', for the window display")).toBe("Tea Shop");
    expect(briefName("A short film, ‘Tea Shop’, for the window display")).toBe("Tea Shop");
  });

  it("takes whichever quoted title comes first, whatever its quote marks", () => {
    expect(briefName("First 'One Night' and then \"Two Nights\"")).toBe("One Night");
  });

  it("is never empty for a brief Start accepts", () => {
    expect(briefName("... ... ...")).toBe("... ... ...");
  });

  it("does not read an apostrophe as a quote", () => {
    expect(briefName("An 80's trailer for the hero's last ride home")).toBe("The hero's last ride home");
    expect(briefName("Don't stop: the band's tour film, shot in the 90's")).toBe("Don't stop");
    // A letter between two apostrophes is a short "and", not a title: the project was named "n".
    expect(briefName("Fish 'n' chips by the sea, a seaside advert")).toBe("Fish 'n' chips by the sea");
  });

  it("else takes a short name from the opening words that does not stop in the middle of a phrase", () => {
    expect(briefName("A square 4K advert for a small bakery, about two minutes")).toBe("A small bakery");
    expect(briefName("Three friends and the sea at night")).toBe("Three friends and the sea");
    expect(briefName("A lighthouse keeper finds a message in a bottle. 1080p, vertical.")).toBe("A lighthouse keeper finds a message");
    expect(briefName("A fox crosses a wide frozen lake, slowly, under a pale winter sun and nothing else moves")).toBe("A fox crosses a wide frozen lake");
    expect(briefName("one two three four five six seven eight nine ten eleven")).toBe("one two three four five six seven eight nine ten eleven");
    expect(briefName("Rain on the")).toBe("Rain");
    expect(briefName("The")).toBe("The");
    expect(briefName("Tea shop advert.")).toBe("Tea shop advert");
    expect(briefName("  Rain,\n  then   sun!  ")).toBe("Rain, then sun");
  });

  it("skips empty quotes and keeps to one line of 200 characters", () => {
    expect(briefName('A film "" about rain on a tin roof at night')).toBe("Rain on a tin roof");
    expect(briefName("... ... ...")).toBe("... ... ...");
    expect(briefName(`"${"x".repeat(300)}"`)).toHaveLength(NAME_MAX);
    expect(briefName("")).toBe("");
  });
});
