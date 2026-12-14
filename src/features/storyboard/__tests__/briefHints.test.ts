import { describe, expect, it } from "vitest";
import fixture from "../../../../tests/fixtures/brief_length_cases.json";
import { BRIEF_MAX, NAME_MAX, briefAspect, briefHints, briefName, briefResolution, briefSeconds, canStart, startProject } from "../briefHints";

const PUPPETS =
  "A one-minute trailer for a puppet fantasy film. One lead character who looks the same in every shot. A tense score. The title at the end. 1080p.";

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
    expect(briefName("An 80's trailer for the hero's last ride home")).toBe("An 80's trailer");
    expect(briefName("Don't stop: the band's tour film, shot in the 90's")).toBe("Don't stop");
    // A letter between two apostrophes is a short "and", not a title: the project was named "n".
    expect(briefName("Fish 'n' chips by the sea, a seaside advert")).toBe("Fish 'n' chips");
  });

  it("else takes a short name from the opening words that does not stop in the middle of a phrase", () => {
    expect(briefName(PUPPETS)).toBe("A one-minute trailer");
    expect(briefName("A square 4K advert for a small bakery, about two minutes")).toBe("A square 4K advert");
    expect(briefName("Three friends and the sea at night")).toBe("Three friends and the sea");
    expect(briefName("A lighthouse keeper finds a message in a bottle. 1080p, vertical.")).toBe("A lighthouse keeper finds a message");
    expect(briefName("A fox crosses a wide frozen lake, slowly, under a pale winter sun and nothing else moves")).toBe("A fox crosses a wide frozen lake");
    expect(briefName("one two three four five six seven eight nine ten eleven")).toBe("one two three four five six");
    expect(briefName("Rain on the")).toBe("Rain");
    expect(briefName("The")).toBe("The");
    expect(briefName("Tea shop advert.")).toBe("Tea shop advert");
    expect(briefName("  Rain,\n  then   sun!  ")).toBe("Rain, then sun");
  });

  it("skips empty quotes and keeps to one line of 200 characters", () => {
    expect(briefName('A film "" about rain on a tin roof at night')).toBe("A film about rain");
    expect(briefName("... ... ...")).toBe("... ... ...");
    expect(briefName(`"${"x".repeat(300)}"`)).toHaveLength(NAME_MAX);
    expect(briefName("")).toBe("");
    expect(BRIEF_MAX).toBe(4000);
  });
});

describe("the shape a brief names", () => {
  it("reads vertical, 9:16, square and widescreen", () => {
    expect(briefAspect("A vertical advert for a tea shop")).toBe("9:16");
    expect(briefAspect("Tea shop advert, 9:16, thirty seconds")).toBe("9:16");
    expect(briefAspect("Tea shop advert in 9x16")).toBe("9:16");
    expect(briefAspect("A 9x16 in 1080p")).toBe("9:16");
    expect(briefAspect("A fisherman reels in the last catch of the day")).toBeNull();
    expect(briefAspect("A slow vertical tracking shot up a lighthouse")).toBeNull();
    expect(briefAspect("Photos pinned in a 4 x 5 grid on a wall")).toBeNull();
    expect(briefAspect("A vertical film with a vertical tracking shot")).toBe("9:16");
    expect(briefAspect("A 1:1 loop of rain")).toBe("1:1");
    // "square", "vertical" and "portrait" on their own, before what is being made
    expect(briefAspect("A square 4K advert for a small bakery")).toBe("1:1");
    expect(briefAspect("a portrait trailer for the shop window")).toBe("9:16");
    expect(briefAspect("A short square loop")).toBe("1:1");
    expect(briefAspect("A film about the town square at night")).toBeNull();
    expect(briefAspect("A portrait of a film director")).toBeNull();
    expect(briefAspect("A widescreen western")).toBe("16:9");
    expect(briefAspect("A western, 16:9")).toBe("16:9");
  });

  it("reads 4:5 for a portrait post or a feed post, and 3:4 only when it is named", () => {
    expect(briefAspect("A 4:5 advert for a tea shop")).toBe("4:5");
    expect(briefAspect("Tea shop advert in 4x5")).toBe("4:5");
    expect(briefAspect("A portrait post about the new menu")).toBe("4:5");
    expect(briefAspect("Three feed posts for the bakery")).toBe("4:5");
    expect(briefAspect("A 3:4 film of the harbour")).toBe("3:4");
    expect(briefAspect("A portrait post, 3:4")).toBe("3:4");
    expect(briefAspect("A 3x4 feed post")).toBe("3:4");
    expect(briefAspect("Meet at 3:45, leave by 14:50")).toBeNull();
  });

  it("reads a reel, shorts and stories as 9:16, but not a short film or a short story", () => {
    expect(briefAspect("A reel of the best goals")).toBe("9:16");
    expect(briefAspect("Cut it for shorts, 20 seconds")).toBe("9:16");
    expect(briefAspect("Make this as a short, 20 seconds")).toBe("9:16");
    expect(briefAspect("A story post for the shop opening")).toBe("9:16");
    expect(briefAspect("Bread at dawn, for my stories.")).toBe("9:16");
    expect(briefAspect("A short film about a short story")).toBeNull();
    expect(briefAspect("For a short while the fox waits. The story of a lighthouse.")).toBeNull();
    expect(briefAspect("A love for stories about the sea")).toBeNull();
  });

  it("reads a post for the feed as 4:5, and a ratio in figures before any word", () => {
    expect(briefAspect("post for our feed")).toBe("4:5");
    expect(briefAspect("A post for our feed about the new menu")).toBe("4:5");
    expect(briefAspect("A portrait of a king, for our feed")).toBe("4:5");
    expect(briefAspect("A post about a feed store")).toBeNull();
    expect(briefAspect("Feed the ducks, post haste")).toBeNull();
    // The figures are what was asked for, whatever the word beside them usually means.
    expect(briefAspect("A feed post in 9:16")).toBe("9:16");
    expect(briefAspect("A reel, 4:5")).toBe("4:5");
    expect(briefAspect("A story post in 4:5")).toBe("4:5");
    expect(briefAspect("A vertical 16:9 is not a thing, make it 9:16")).toBe("16:9");
  });

  it("does not read clothes, fishing or old film as a shape", () => {
    expect(briefAspect("A boy in red shorts runs on the beach")).toBeNull();
    expect(briefAspect("A man in shorts walks his dog")).toBeNull();
    expect(briefAspect("A fishing reel spins on a pier")).toBeNull();
    expect(briefAspect("An old film reel in a dusty attic")).toBeNull();
    expect(briefAspect("a story about a short man")).toBeNull();
    expect(briefAspect("portrait of my dog")).toBeNull();
    expect(briefAspect("A highlight reel of the season")).toBe("9:16");
    expect(briefAspect("Make it for shorts")).toBe("9:16");
    expect(briefAspect("Three shorts about the bakery")).toBe("9:16");
  });

  it("reads portrait, square and landscape only as a format", () => {
    expect(briefAspect("Shot in portrait for phones")).toBe("9:16");
    expect(briefAspect("A portrait video of the harbour")).toBe("9:16");
    expect(briefAspect("Tea shop advert. Portrait. Warm light.")).toBe("9:16");
    expect(briefAspect("A square film about bread")).toBe("1:1");
    expect(briefAspect("Bread, baked at dawn, square, 30 seconds")).toBe("1:1");
    expect(briefAspect("Landscape format, slow pans")).toBe("16:9");
    expect(briefAspect("A portrait of a king in his hall")).toBeNull();
    expect(briefAspect("A king sits for his portrait")).toBeNull();
    expect(briefAspect("Market day in the town square")).toBeNull();
    expect(briefAspect("A wide mountain landscape at dusk")).toBeNull();
  });

  it("takes the shape named first, and none when none is named", () => {
    expect(briefAspect("A vertical cut first, then a widescreen one")).toBe("9:16");
    expect(briefAspect(PUPPETS)).toBeNull();
    expect(briefAspect("A film at 11:15 in the morning")).toBeNull();
    expect(briefAspect("")).toBeNull();
  });
});

describe("the resolution a brief names", () => {
  it("reads the sizes the format picker offers", () => {
    expect(briefResolution(PUPPETS)).toBe("1080p");
    expect(briefResolution("in 1080P please")).toBe("1080p");
    expect(briefResolution("Full HD, 24 fps")).toBe("1080p");
    expect(briefResolution("1920x1080 at 24 fps")).toBe("1080p");
    expect(briefResolution("A 4K nature film")).toBe("2160p");
    expect(briefResolution("a 4k nature film")).toBe("2160p");
    expect(briefResolution("Nature film in UHD")).toBe("2160p");
    expect(briefResolution("Nature film, 2160p")).toBe("2160p");
    expect(briefResolution("3840 x 2160, slow")).toBe("2160p");
    expect(briefResolution("A 1440p loop")).toBe("1440p");
    expect(briefResolution("A quick 720p draft")).toBe("720p");
    expect(briefResolution("A rough 480p test")).toBe("480p");
  });

  it("takes the size named first", () => {
    expect(briefResolution("A 1080p film, with a 4K poster later")).toBe("1080p");
    expect(briefResolution("4K if it fits, else 1080p")).toBe("2160p");
  });

  it("reads none from other numbers", () => {
    expect(briefResolution("A film about a 14k gold ring")).toBeNull();
    expect(briefResolution("1080 puppets and 4 kings")).toBeNull();
    expect(briefResolution("An HD-looking film from the 80's")).toBeNull();
    expect(briefResolution("")).toBeNull();
  });
});

describe("the length a brief names", () => {
  it.each(fixture.cases)("reads $seconds from '$brief' as the backend does", ({ brief, seconds }) => {
    expect(briefSeconds(brief)).toBe(seconds);
  });

  it("reads the words the start card's own example uses", () => {
    expect(briefSeconds("1 minute")).toBe(60);
    expect(briefSeconds("90 seconds")).toBe(90);
    expect(briefSeconds("two minute")).toBe(120);
    expect(briefSeconds("a film with an 80's feel")).toBeNull();
  });
});

describe("every hint at once", () => {
  it("reads the example brief", () => {
    expect(briefHints(PUPPETS)).toEqual({ name: "A one-minute trailer", aspect: null, resolution: "1080p", seconds: 60 });
  });

  it("reads a brief that names everything", () => {
    expect(briefHints('"Night Bus": a vertical 4K film, 90 seconds, set in the 80\'s')).toEqual({
      name: "Night Bus",
      aspect: "9:16",
      resolution: "2160p",
      seconds: 90,
    });
  });

  it("gives no format and no length when the brief names none", () => {
    expect(briefHints("A tea shop advert with a warm look")).toEqual({ name: "A tea shop advert", aspect: null, resolution: null, seconds: null });
  });
});

describe("when Start is offered", () => {
  it("waits for a few words", () => {
    expect(canStart("")).toBe(false);
    expect(canStart("   ")).toBe(false);
    expect(canStart("A trailer")).toBe(false);
    expect(canStart("A puppet trailer")).toBe(true);
  });
});

describe("what Start makes from a brief", () => {
  it("names the project, keeps the default format and saves the brief and its length", () => {
    expect(startProject(`  ${PUPPETS}\n`)).toEqual({
      name: "A one-minute trailer",
      defaults: { width: 1920, height: 1080, resolution: "1080p", fps: 24, exportPreset: "16:9" },
      plan: { brief: PUPPETS, filmSeconds: 60 },
    });
  });

  it("makes a 16:9, 720p, 24 fps film with no set length when the brief names none", () => {
    expect(startProject("A tea shop advert with a warm look")).toEqual({
      name: "A tea shop advert",
      defaults: { width: 1280, height: 720, resolution: "720p", fps: 24, exportPreset: "16:9" },
      plan: { brief: "A tea shop advert with a warm look" },
    });
  });

  it("makes a 1080 x 1350 film for a portrait post at 1080p", () => {
    expect(startProject("A portrait post for the bakery, 1080p").defaults).toEqual({
      width: 1080, height: 1350, resolution: "1080p", fps: 24, exportPreset: "4:5",
    });
  });

  it("follows a shape and a size named in the brief", () => {
    expect(startProject('"Night Bus": a vertical 4K film, 90 seconds')).toMatchObject({
      name: "Night Bus",
      defaults: { width: 2160, height: 3840, resolution: "2160p", exportPreset: "9:16" },
      plan: { filmSeconds: 90 },
    });
  });

  it("leaves out a length the plan cannot hold", () => {
    expect(startProject("A 12 minute documentary about bees").plan).toEqual({ brief: "A 12 minute documentary about bees" });
    expect(startProject("A ten minute documentary about bees").plan.filmSeconds).toBe(600);
  });
});
