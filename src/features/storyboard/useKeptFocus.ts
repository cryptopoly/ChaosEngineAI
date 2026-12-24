/**
 * Where the focus goes when the control that has it goes away or is switched off (SF-16). A main action does that to its
 * own button (Suggest shots, Make 4 pictures, Export), and the browser then drops the focus to the page's body, from
 * where the keyboard starts again at the top. Here it goes to the step line, which says where the step stands and has
 * Back and Next right behind it; on the Board and the Editor, which have none, to the open tab. A control that is only
 * off while a change is saved gets the focus back. A button that hands the focus on itself (`useFocusHandOn`) goes first,
 * and an open modal dialog keeps its own Tab stops, so nothing behind it is taken.
 */
import { useEffect, useRef, type RefObject } from "react";

const isOff = (el: HTMLElement) => !el.isConnected || el.matches(":disabled");

export function useKeptFocus(root: RefObject<HTMLElement>, { saving, open }: { saving: boolean; open: boolean }) {
  const last = useRef<{ el: HTMLElement; modal: Element | null; keyboard: boolean } | null>(null);
  const now = useRef({ saving });
  now.current.saving = saving;

  const toStep = useRef((keyboard: boolean) => {
    const target = root.current?.querySelector<HTMLElement>(".stage-rail__message") ?? root.current?.querySelector<HTMLElement>(".project-shell__panel");
    if (!target) return;
    target.tabIndex = -1;
    // Only a keyboard user is taken there; after a click the page stays where it is.
    target.focus({ preventScroll: !keyboard });
  }).current;

  const settle = useRef(() => {
    const lost = last.current;
    if (!lost || now.current.saving) return;
    const active = document.activeElement;
    if (active && active !== document.body && active !== lost.el) return; // it went on by itself
    if (isOff(lost.el)) {
      if (!lost.modal?.isConnected) toStep(lost.keyboard);
    } else if (active !== lost.el) lost.el.focus({ preventScroll: true });
  }).current;

  useEffect(() => {
    const host = root.current;
    if (!host) return;
    const onFocus = (event: FocusEvent) => {
      const el = event.target as HTMLElement;
      last.current = host.contains(el) ? { el, modal: el.closest('[aria-modal="true"]'), keyboard: el.matches(":focus-visible") } : null;
    };
    // Left on purpose (a click on the page, Escape in a field): nothing to give back. Told apart once React is done.
    const onBlur = () => {
      const left = last.current;
      queueMicrotask(() => {
        if (left && last.current === left && !isOff(left.el)) last.current = null;
      });
    };
    const watch = new MutationObserver(() => {
      if (last.current && isOff(last.current.el)) queueMicrotask(settle);
    });
    watch.observe(host, { subtree: true, childList: true, attributes: true, attributeFilter: ["disabled"] });
    document.addEventListener("focusin", onFocus);
    host.addEventListener("focusout", onBlur);
    return () => {
      watch.disconnect();
      document.removeEventListener("focusin", onFocus);
      host.removeEventListener("focusout", onBlur);
    };
  }, [root, settle]);

  useEffect(() => {
    if (!saving) settle();
  }, [saving, settle]);

  // Opened with Start or from a card, both gone with the list: the project starts at its step line, not at the body.
  useEffect(() => {
    if (open && document.activeElement === document.body && navigator.userActivation?.hasBeenActive) toStep(true);
  }, [open, toStep]);
}
