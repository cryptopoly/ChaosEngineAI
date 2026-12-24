import { useEffect } from "react";

/** The text fields the person typed in. A field keeps its value when it leaves the page, and is empty once it is sent. */
const fields = new Set<HTMLTextAreaElement>();
/** One of them left the page with its text: the app keeps that text until it ends. */
let left = false;

function letGo(): void {
  for (const field of fields) {
    if (field.isConnected) continue;
    left ||= field.value.trim() !== "";
    fields.delete(field); // it would hold the whole page it was on
  }
}

export function noteTyping(target: EventTarget | null): void {
  if ((target as Element | null)?.tagName !== "TEXTAREA") return;
  letGo();
  fields.add(target as HTMLTextAreaElement);
}

/** Whether text was typed, on any page, that may not be sent or saved. */
export function hasTypedText(): boolean {
  letGo();
  return left || [...fields].some((field) => field.value.trim() !== "");
}

/** Keeps `hasTypedText` right; `page`: the page that is open. */
export function useTypedText(page: string): void {
  useEffect(() => {
    const note = (event: Event) => noteTyping(event.target);
    document.addEventListener("input", note, true);
    return () => document.removeEventListener("input", note, true);
  }, []);
  useEffect(letGo, [page]);
}
