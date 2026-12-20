import { describe, expect, it } from "vitest";

import { isStopCandidate } from "../ProcessTable";

const worker = { pid: 7, name: "python", owner: "ChaosEngineAI", kind: "mlx_worker" as const, memoryGb: 1, cpuPercent: 0 };

describe("isStopCandidate", () => {
  it("offers Stop for this backend's idle worker", () => {
    expect(isStopCandidate({ ...worker, ownedHere: true })).toBe(true);
    // An older backend that does not send ownedHere keeps its button.
    expect(isStopCandidate(worker)).toBe(true);
  });

  it("offers no Stop for another backend's worker, which this backend may not stop", () => {
    expect(isStopCandidate({ ...worker, ownedHere: false })).toBe(false);
  });
});
