/**
 * What stops an installed video model from making a clip, for the Studio's status line: the line
 * must never say a model is ready (or loads on the first run) while the engine it runs on is
 * missing. The install or restart itself is on the page right under the line.
 */
export type EngineProblem = "ltx2" | "longLive" | "restart" | "runtime" | "mlxVideo" | "gpuInactive";

export function videoEngineProblem(facts: {
  /** The row runs on the LTX-2.3 MLX engine and that engine is not installed. */
  ltx2Missing: boolean;
  /** The row is a LongLive row and its engine is not installed. */
  longLiveMissing: boolean;
  /** A GPU runtime was installed and the backend has not been restarted yet. */
  restartRequired: boolean;
  /** The engine this row uses reports it can make clips. */
  engineAvailable: boolean;
  /** The row runs on mlx-video and mlx-video is not installed. */
  mlxVideoMissing: boolean;
  /** The engine is there but would run on the processor (the wrong torch build for this card). */
  gpuInactive: boolean;
}): EngineProblem | null {
  if (facts.ltx2Missing) return "ltx2";
  if (facts.longLiveMissing) return "longLive";
  if (facts.restartRequired) return "restart";
  if (!facts.engineAvailable) return "runtime";
  if (facts.mlxVideoMissing) return "mlxVideo";
  if (facts.gpuInactive) return "gpuInactive";
  return null;
}
