/**
 * Opens Chat Models on one row: the page is asked for from elsewhere (Start here, Chat without a model) and brings
 * the row into view with the keyboard on it, instead of starting at the top of a long list (FS-04).
 */
import { useEffect, useRef } from "react";

let asked: string | null = null;

/** ``id`` is the catalogue row's. Ask before the page opens. */
export function askForModelRow(id: string): void {
  asked = `catalog:${id}`;
}

/** On the page: once the row asked for is drawn, shows it and puts the keyboard on its name. */
export function useAskedModelRow(): void {
  const wanted = useRef<string | null>(null);
  useEffect(() => {
    if (asked) {
      wanted.current = asked;
      asked = null;
    }
    if (!wanted.current) return;
    const row = document.querySelector<HTMLElement>(`[data-model-id="${CSS.escape(wanted.current)}"]`);
    if (!row) return; // the catalogue is not here yet
    wanted.current = null;
    row.scrollIntoView({ block: "center" });
    row.querySelector<HTMLElement>(".models-card__toggle")?.focus({ preventScroll: true });
  });
}
