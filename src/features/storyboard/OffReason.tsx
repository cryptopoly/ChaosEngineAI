/**
 * Why a button is off, as a short muted line on the page (STUDIO-1): a `title` tooltip alone never reaches keyboard or
 * touch users. The button points at it with `aria-describedby`, so a screen reader reads it with the button's name.
 */
export function OffReason({ id, text, testId }: { id: string; text: string | null | undefined; testId?: string }) {
  if (!text) return null;
  return <span id={id} className="off-reason" data-testid={testId ?? "off-reason"}>{text}</span>;
}
