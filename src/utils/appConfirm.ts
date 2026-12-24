/**
 * In-app confirmation: ``appConfirm(message, options)`` resolves true on the confirm button, false on Cancel, the
 * backdrop or Escape. ``AppConfirmHost`` (mounted once beside the app root) draws the asks one at a time. It
 * replaces ``window.confirm``, which the Linux desktop app shows as a platform dialog outside the app's styling.
 * With no host mounted (a test that renders one component) an ask answers false, the safe side.
 */

import i18next from "i18next";

export type ConfirmTone = "default" | "danger";

export interface ConfirmOptions {
  /** Short title above the message. */
  title?: string;
  confirmLabel?: string;
  cancelLabel?: string;
  /** "danger" draws the confirm button as a destructive action. */
  tone?: ConfirmTone;
  /** Shown before the asks that are already open (closing the app). */
  first?: boolean;
}

export interface ConfirmRequest extends ConfirmOptions {
  id: number;
  message: string;
  resolve: (answer: boolean) => void;
}

type Listener = (queue: readonly ConfirmRequest[]) => void;

let nextId = 1;
let queue: ConfirmRequest[] = [];
const listeners = new Set<Listener>();

function emit() {
  for (const listener of listeners) listener(queue);
}

export function appConfirm(message: string, options: ConfirmOptions = {}): Promise<boolean> {
  if (listeners.size === 0) return Promise.resolve(false);
  return new Promise<boolean>((resolve) => {
    const request = { ...options, id: nextId++, message, resolve };
    queue = options.first ? [request, ...queue] : [...queue, request];
    emit();
  });
}

/** Answer the ask with ``id`` and drop it from the queue. */
export function answerConfirm(id: number, answer: boolean): void {
  const request = queue.find((item) => item.id === id);
  if (!request) return;
  queue = queue.filter((item) => item.id !== id);
  emit();
  request.resolve(answer);
}

export function subscribeConfirm(listener: Listener): () => void {
  listeners.add(listener);
  listener(queue);
  return () => {
    listeners.delete(listener);
    // The last host going away answers what it left open, so no caller waits for ever.
    if (listeners.size === 0) {
      const open = queue;
      queue = [];
      for (const request of open) request.resolve(false);
    }
  };
}

export type ConfirmVerb = "delete" | "remove" | "stop" | "move" | "reinstall";

const VERB_LABELS: Record<ConfirmVerb, string> = {
  delete: "Delete",
  remove: "Remove",
  stop: "Stop",
  move: "Move",
  reinstall: "Reinstall",
};

/** ``appConfirm`` with the action named on the confirm button; deleting, removing and stopping are destructive. */
export function appConfirmAction(message: string, verb: ConfirmVerb, options: ConfirmOptions = {}): Promise<boolean> {
  return appConfirm(message, {
    confirmLabel: i18next.t(`common:appConfirm.${verb}`, { defaultValue: VERB_LABELS[verb] }),
    tone: verb === "delete" || verb === "remove" || verb === "stop" ? "danger" : "default",
    ...options,
  });
}
