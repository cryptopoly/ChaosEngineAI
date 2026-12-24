/**
 * The second click of a double click lands on what the first one put under the pointer: the Download button of
 * another model, because the started row moved up, or Pause (MS-05). For half a second after a click on Download such
 * a click does nothing. A click somewhere else works as always.
 */
const GUARD_MS = 500;
const SAME_PLACE_PX = 24;

let until = 0;
let place: { x: number; y: number } | null = null;

function swallow(event: MouseEvent): void {
  // Late, or somewhere else: it is not the rest of a double click, and nothing after it is.
  if (event.timeStamp > until || (place && Math.hypot(event.clientX - place.x, event.clientY - place.y) > SAME_PLACE_PX)) {
    window.removeEventListener("click", swallow, true);
    return;
  }
  until = event.timeStamp + GUARD_MS;
  event.preventDefault();
  event.stopImmediatePropagation();
}

/** Starts it at the place of `click`; without one (a question that just closed) for the whole page. A key press counts
 * as a click at 0, 0, so Enter held down is covered too. */
export function guardClicks(click?: { clientX: number; clientY: number; timeStamp: number }): void {
  if (typeof window === "undefined") return;
  until = (click?.timeStamp ?? performance.now()) + GUARD_MS;
  place = click ? { x: click.clientX, y: click.clientY } : null;
  window.addEventListener("click", swallow, true);
}
