/**
 * Asks before the page is closed or loaded again while something here is only in its memory: a recording that runs,
 * one without its text, files that wait, a correction that is not saved. ``what`` names the owner of the reason.
 */
const reasons = new Set<string>();

function ask(event: BeforeUnloadEvent): void {
  event.preventDefault();
  // WebKit asks only when this is set.
  event.returnValue = true;
}

export function keepPage(what: string, needed: boolean): void {
  const asked = reasons.size > 0;
  if (needed) reasons.add(what);
  else reasons.delete(what);
  if (reasons.size > 0 === asked || typeof window === "undefined") return;
  if (asked) window.removeEventListener("beforeunload", ask);
  else window.addEventListener("beforeunload", ask);
}
