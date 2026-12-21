/**
 * Shortens a long path in the middle ("/Users/me/…/upscaled"), so both the start and the folder's own name stay
 * readable in one line. The full text belongs in a `title` beside it.
 */
export function middleTruncate(text: string, max = 48): string {
  if (text.length <= max) return text;
  const keep = max - 1;
  const head = Math.ceil(keep / 2);
  const tail = Math.floor(keep / 2);
  return `${text.slice(0, head)}…${text.slice(text.length - tail)}`;
}
