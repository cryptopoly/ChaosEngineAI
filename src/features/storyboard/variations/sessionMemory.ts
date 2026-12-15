/**
 * What the Variations panel remembers for this session only (in memory, gone after a restart):
 * - which new variations the owner has looked at (opened large, compared or used): they stop being marked New;
 * - which picture a "more clips" run started from, so its waiting tiles show in that picture's row before the first
 *   clip lands (the run record does not name it).
 */
const seen = new Set<string>();
const sources = new Map<string, string>();

export function markSeen(projectId: string, takeIds: readonly string[]): void {
  for (const id of takeIds) seen.add(`${projectId}:${id}`);
}

export function seenTakes(projectId: string): Set<string> {
  const prefix = `${projectId}:`;
  const out = new Set<string>();
  for (const key of seen) if (key.startsWith(prefix)) out.add(key.slice(prefix.length));
  return out;
}

export function rememberClipSource(projectId: string, shotId: string, takeId: string): void {
  sources.set(`${projectId}:${shotId}`, takeId);
}

export function rememberedClipSource(projectId: string, shotId: string): string | null {
  return sources.get(`${projectId}:${shotId}`) ?? null;
}
