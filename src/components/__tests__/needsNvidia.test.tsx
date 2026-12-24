import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import type { EngineMissing } from "../../types";
import { EngineMissingNotice } from "../EngineMissingNotice";
import { engineMissingText, engineStatusText } from "../studio/engineText";

const GAP = { engine: "nvidia", name: "NVIDIA", installable: false, message: "It needs an NVIDIA graphics card, and none was found in this computer." } as EngineMissing;

describe("a clip model that needs an NVIDIA card (VID-13)", () => {
  it("says so in its own words: no engine that is left out, nothing to install", () => {
    expect(engineMissingText(GAP)).toBe("This model runs only on an NVIDIA graphics card, and none was found in this computer. Choose another model.");
    expect(engineStatusText(GAP)).toBe("Needs an NVIDIA graphics card");
    expect(renderToStaticMarkup(<EngineMissingNotice gap={GAP} />)).not.toContain("<button");
  });
});
