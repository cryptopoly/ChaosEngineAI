/**
 * Where the focus goes when the control that has it goes away or is switched off (SF-16): the browser drops it to the
 * page's body.
 * - A button that starts the step's work (`data-starts-work`: Suggest shots, Make 4 pictures, Export) hands it to the
 *   step line, which says where the step stands and has Back and Next right behind it; so does a step that is left. The
 *   Board and the Editor have no step line: there it is the open tab.
 * - Any other control hands it to the nearest one that works, so a long list keeps its place: Longer for Shorter at its
 *   end, the next row's Remove, a section's name after it was typed.
 * A control that is only off while a change is saved gets the focus back. A button that hands the focus on itself
 * (`useFocusHandOn`) goes first, and an open modal dialog keeps its own Tab stops, so nothing behind it is taken.
 */
import { useEffect, useRef, type RefObject } from "react";
import { DIALOG_FOCUSABLE } from "../../hooks/useDialogFocus";

interface Held {
  el: HTMLElement;
  modal: Element | null;
  keyboard: boolean;
  /** What had the focus before the dialog around `el` opened. */
  opener: Held | null;
  /** Where a control that was taken out of the page stood: in `part`, after `before`; `row` is what went with it. */
  gap: { part: Node; before: Node | null; row: Element } | null;
}

/** The buttons that start a step's work. */
const STARTS_WORK = "[data-starts-work], .project-shell__do-rest";

const isOff = (el: HTMLElement) => !el.isConnected || el.matches(":disabled");
const isShown = (el: HTMLElement) => (el.checkVisibility ? el.checkVisibility() : el.getClientRects().length > 0);
const works = (el: HTMLElement) => el.tabIndex >= 0 && isShown(el);

/** Follows where `held` stood through a change of the page. */
function follow(held: Held | null, records: MutationRecord[]) {
  if (!held) return;
  for (const { target, removedNodes, previousSibling } of records) {
    for (const gone of removedNodes) {
      if (gone.contains(held.gap?.part ?? held.el)) held.gap = { part: target, before: previousSibling, row: held.gap?.row ?? (gone as Element) };
      else if (held.gap?.before === gone) held.gap.before = previousSibling;
    }
  }
  if (held.el.isConnected) held.gap = null; // only moved
  follow(held.opener, records);
}

/** The same control in the row that took the place of the lost one's, else in the row before it. */
function sameInNextRow({ el, gap }: Held): HTMLElement | null {
  if (!gap || gap.row === el) return null;
  const alike = (row: Element) => [...row.querySelectorAll<HTMLElement>(el.tagName)].filter((c) => c.className === el.className);
  const own = alike(gap.row);
  for (const row of [gap.before ? gap.before.nextSibling : gap.part.firstChild, gap.before]) {
    if (!(row instanceof Element) || row.tagName !== gap.row.tagName) continue;
    const found = alike(row);
    const same = found.length === own.length ? found[own.indexOf(el)] : null;
    if (same && !isOff(same) && works(same)) return same;
  }
  return null;
}

/** The first control that works after the lost one, else the last before it, in the smallest part of the page around it
 * that has one; null when that part is a whole step (`ends`). */
function nearest(held: Held, ends: (part: Element) => boolean): HTMLElement | null {
  let before = held.gap ? held.gap.before : held.el;
  let part = held.gap ? (held.gap.part as Element) : held.el.parentElement;
  if (part && !ends(part)) {
    const same = sameInNextRow(held);
    if (same) return same;
  }
  for (; part && !ends(part); before = part, part = part.parentElement) {
    const controls = [...part.querySelectorAll<HTMLElement>(DIALOG_FOCUSABLE)].filter(works);
    const isAfter = (control: HTMLElement) => {
      const place = before ? before.compareDocumentPosition(control) : Node.DOCUMENT_POSITION_FOLLOWING;
      return Boolean(place & Node.DOCUMENT_POSITION_FOLLOWING) && !(place & Node.DOCUMENT_POSITION_CONTAINED_BY);
    };
    const found = controls.find(isAfter) ?? controls[controls.length - 1];
    if (found) return found;
  }
  return null;
}

export function useKeptFocus(root: RefObject<HTMLElement>, { saving, open }: { saving: boolean; open: boolean }) {
  const last = useRef<Held | null>(null);
  const handedOn = useRef(false);
  const now = useRef({ saving });
  now.current.saving = saving;

  const take = useRef((target: HTMLElement, keyboard: boolean) => {
    // Only a keyboard user is taken there; after a click the page stays where it is.
    target.focus({ preventScroll: !keyboard });
    handedOn.current = true;
  }).current;

  const toStep = useRef((keyboard: boolean) => {
    const target = root.current?.querySelector<HTMLElement>(".stage-rail__message") ?? root.current?.querySelector<HTMLElement>(".project-shell__panel");
    if (!target) return;
    target.tabIndex = -1;
    take(target, keyboard);
  }).current;

  const settle = useRef(() => {
    let lost = last.current;
    if (!lost || now.current.saving) return;
    const active = document.activeElement;
    if (active && active !== document.body && active !== lost.el) return; // it went on by itself
    if (isOff(lost.el) && lost.modal) {
      if (lost.modal.isConnected) return;
      // The dialog closed and could not give the focus back: its opener is off, or gone with what the dialog removed.
      while (lost?.modal && !lost.modal.isConnected) lost = lost.opener;
      if (!lost) return toStep(last.current!.keyboard);
    }
    if (!isOff(lost.el)) {
      if (active !== lost.el) lost.el.focus({ preventScroll: true });
      return;
    }
    const message = root.current?.querySelector(".stage-rail__message") ?? null;
    const ends = (part: Element) => part === root.current || part.matches(".project-shell__panel")
      || part.closest(".stage-rail__panel") !== null || part.contains(message ?? root.current);
    const target = lost.el.matches(STARTS_WORK) ? null : nearest(lost, ends);
    if (target) take(target, lost.keyboard);
    else toStep(lost.keyboard);
  }).current;

  useEffect(() => {
    const host = root.current;
    if (!host) return;
    const hold = (el: HTMLElement, keyboard: boolean) => {
      const from = last.current;
      const modal = el.closest('[aria-modal="true"]');
      last.current = host.contains(el)
        ? { el, modal, keyboard, opener: modal && from ? (from.modal === modal ? from.opener : from) : null, gap: null }
        : null;
    };
    const onFocus = (event: FocusEvent) => hold(event.target as HTMLElement, (event.target as HTMLElement).matches(":focus-visible"));
    // Left on purpose (a click on the page, Escape in a field): nothing to give back. Told apart once React is done.
    const onBlur = (event: FocusEvent) => {
      // To another control: held already now, since a field that saves as it is left can switch that control off first.
      if (event.relatedTarget) return hold(event.relatedTarget as HTMLElement, Boolean(last.current?.keyboard));
      const left = last.current;
      queueMicrotask(() => {
        if (left && last.current === left && !isOff(left.el)) last.current = null;
      });
    };
    // A key held down on Shorter or Remove must not go on to work the control that took over from it.
    const onKey = (event: KeyboardEvent) => {
      if (!event.repeat) handedOn.current = false;
      else if (handedOn.current && (event.key === "Enter" || event.key === " ")) event.preventDefault();
    };
    const watch = new MutationObserver((records) => {
      follow(last.current, records);
      if (last.current && isOff(last.current.el)) queueMicrotask(settle);
    });
    watch.observe(host, { subtree: true, childList: true, attributes: true, attributeFilter: ["disabled"] });
    document.addEventListener("focusin", onFocus);
    document.addEventListener("keydown", onKey, true);
    host.addEventListener("focusout", onBlur);
    return () => {
      watch.disconnect();
      document.removeEventListener("focusin", onFocus);
      document.removeEventListener("keydown", onKey, true);
      host.removeEventListener("focusout", onBlur);
    };
  }, [root, settle]);

  useEffect(() => {
    if (!saving) queueMicrotask(settle); // after the watch has told what the save took out of the page
  }, [saving, settle]);

  // Opened with Start or from a card, both gone with the list: the project starts at its step line, not at the body.
  useEffect(() => {
    if (open && document.activeElement === document.body && navigator.userActivation?.hasBeenActive) toStep(true);
  }, [open, toStep]);
}
