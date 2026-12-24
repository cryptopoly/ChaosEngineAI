import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { AgentAccessHint } from "../AgentAccessPanel";

const hint = (enabled: boolean, remote?: boolean) => renderToStaticMarkup(<AgentAccessHint enabled={enabled} remote={remote} />);

describe("the sentence of Agent access (AA-21)", () => {
  it("says only on this computer while no other one can reach the server", () => {
    for (const html of [hint(true, false), hint(false, false), hint(true), hint(false)]) {
      expect(html).toContain("only on this computer");
      expect(html).not.toContain("other computers");
    }
    expect(hint(false, false)).toContain("Off by default.");
  });

  it("says that other computers can use it too while LAN access is on", () => {
    for (const html of [hint(true, true), hint(false, true)]) {
      expect(html).toContain("This server is open to other computers");
      expect(html).toContain("with the token");
      expect(html).not.toContain("only on this computer");
    }
    expect(hint(true, true)).not.toContain("Off by default.");
    expect(hint(false, true)).toContain("Off by default.");
  });
});
