/** Install request the TurboQuant card's "Update available" sends: rebuild llama-server-turbo even though it is there. */
export const TURBO_UPDATE_REQUEST = "turboquant:update";

/** The strategy an install request is for, and whether llama-server-turbo is (re)built first. */
export function planStrategyInstall(request: string, turboInstalled: boolean): { strategyId: string; buildTurbo: boolean } {
  const rebuildTurbo = request === TURBO_UPDATE_REQUEST;
  const strategyId = rebuildTurbo ? "turboquant" : request;
  return { strategyId, buildTurbo: strategyId === "turboquant" && (rebuildTurbo || !turboInstalled) };
}
