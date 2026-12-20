import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { StrategyInstallTerminal, formatElapsed } from "../StrategyInstallTerminal";
import type { StrategyInstallLog } from "../../types";

// eslint-disable-next-line @typescript-eslint/no-explicit-any
declare function require(id: string): any;
const { readFileSync } = require("node:fs") as { readFileSync: (p: URL, enc: string) => string };

function log(step: StrategyInstallLog["steps"][number]): StrategyInstallLog {
  return { strategyId: "turboquant", label: "TurboQuant", status: "running", startedAt: "now", steps: [step] };
}

describe("StrategyInstallTerminal", () => {
  it("shows a running build's output so far, its elapsed time and current step", () => {
    const markup = renderToStaticMarkup(
      <StrategyInstallTerminal
        label="TurboQuant"
        log={log({
          id: "llama-server-turbo", label: "Build llama-server-turbo", command: "./scripts/build-llama-turbo.sh",
          status: "running", output: "==> Cloning the fork\nCloning into ...",
          progress: { elapsedSeconds: 185, step: "Cloning the fork" },
        })}
      />,
    );
    expect(markup).toContain("[RUNNING] Build llama-server-turbo · 3m 05s · now: Cloning the fork");
    expect(markup).toContain("Cloning into ...");
    // the summary line carries it too, since the output scrolls to the newest lines
    expect(markup).toContain('<span class="strategy-install-terminal-progress">3m 05s · now: Cloning the fork</span>');
    expect(markup).not.toContain("(no output)");
  });

  it("says it is waiting rather than '(no output)' before the first line", () => {
    const markup = renderToStaticMarkup(
      <StrategyInstallTerminal
        label="TurboQuant"
        log={log({ id: "x", label: "Build", command: "b", status: "running", output: "" })}
      />,
    );
    expect(markup).toContain("(waiting for output)");
  });

  it("formats elapsed time", () => {
    expect(formatElapsed(0)).toBe("0s");
    expect(formatElapsed(59.9)).toBe("59s");
    expect(formatElapsed(600)).toBe("10m 00s");
  });

  it("keeps long output lines inside the terminal instead of widening the strategy cards", () => {
    // white-space: pre lines set the min-content width; without containment a running build pushed the cache
    // strategy column past the form, which then scrolled sideways and clipped the card text.
    const css = readFileSync(new URL("../../styles.css", import.meta.url), "utf8");
    const rule = /\.strategy-install-terminal \{([^}]*)\}/.exec(css)?.[1] ?? "";
    expect(rule).toMatch(/min-width:\s*0/);
    expect(rule).toMatch(/contain:\s*inline-size/);
  });
});

describe("Cancel for a running llama-server-turbo build (B1442)", () => {
  const step = (id: string, status: "running" | "success") => ({
    id, label: "Build", command: "b", status, output: "",
  });

  it("offers Cancel while the turbo build runs", () => {
    const markup = renderToStaticMarkup(
      <StrategyInstallTerminal label="TurboQuant" log={log(step("llama-server-turbo", "running"))} />,
    );
    expect(markup).toContain(">Cancel</button>");
  });

  it("offers none for a pip step or a finished build", () => {
    expect(renderToStaticMarkup(<StrategyInstallTerminal label="TurboQuant" log={log(step("pip", "running"))} />))
      .not.toContain(">Cancel</button>");
    expect(renderToStaticMarkup(
      <StrategyInstallTerminal label="TurboQuant" log={{ ...log(step("llama-server-turbo", "success")), status: "success" }} />,
    )).not.toContain(">Cancel</button>");
  });
});
