/** Loaded clips that are out of sight, oldest first. A few keep their file, so scrolling back a little shows them at
 * once; past that number the one out of sight longest gives its file up. */
export const KEEP_IDLE_CLIPS = 8;

const idle = new Set<() => void>();

export function parkClip(release: () => void): void {
  idle.delete(release);
  idle.add(release);
  for (const oldest of idle) {
    if (idle.size <= KEEP_IDLE_CLIPS) return;
    idle.delete(oldest);
    oldest();
  }
}

export function unparkClip(release: () => void): void {
  idle.delete(release);
}
