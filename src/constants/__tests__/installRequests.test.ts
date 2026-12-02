import { describe, expect, it } from "vitest";
import { TURBO_UPDATE_REQUEST, planStrategyInstall } from "../installRequests";

describe("TurboQuant install and update requests", () => {
  it("builds llama-server-turbo only when it is missing on a plain install", () => {
    expect(planStrategyInstall("turboquant", false)).toEqual({ strategyId: "turboquant", buildTurbo: true });
    expect(planStrategyInstall("turboquant", true)).toEqual({ strategyId: "turboquant", buildTurbo: false });
  });

  it("rebuilds the installed binary when Update available is pressed", () => {
    expect(planStrategyInstall(TURBO_UPDATE_REQUEST, true)).toEqual({ strategyId: "turboquant", buildTurbo: true });
  });

  it("leaves other strategies alone", () => {
    expect(planStrategyInstall("triattention", false)).toEqual({ strategyId: "triattention", buildTurbo: false });
  });
});
