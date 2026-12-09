import type { MouseEvent } from "react";

/**
 * Close-on-backdrop for dialogs, as a press-and-release on the backdrop.
 *
 * A bare `onClick` on the overlay also fires when a press starts inside the
 * dialog (on a slider thumb, in a text field while selecting) and the pointer
 * is released outside it, because the browser dispatches the click on the
 * nearest element holding both ends of the gesture, which is the overlay. The
 * dialog then vanished mid-drag. Here the dialog closes only when the press
 * began on the backdrop itself and the release is on it too.
 *
 * Not a hook, so it also works in components that return early before their
 * overlay. One pointer is down at a time, so the shared reference is safe.
 *
 * Usage: `<div className="modal-overlay" {...backdropDismiss(onClose)}>`.
 */
let pressStartedOn: EventTarget | null = null;

export function backdropDismiss(onDismiss: () => void) {
  return {
    onMouseDown: (event: MouseEvent<HTMLElement>) => {
      pressStartedOn = event.target === event.currentTarget ? event.currentTarget : null;
    },
    onClick: (event: MouseEvent<HTMLElement>) => {
      const pressedHere = pressStartedOn === event.currentTarget;
      pressStartedOn = null;
      if (pressedHere && event.target === event.currentTarget) onDismiss();
    },
  };
}
