/** The message of whatever a failed call threw. */
export function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}
