/**
 * Where the focus goes when the control that has it goes away or is switched off (SF-16): the browser drops it to the
 * page's body.
 * - A button that starts the step's work (`data-starts-work`: Suggest shots, Make 4 pictures, Export) hands it to the
 *   step line, which says where the step stands and has Back and Next right behind it; so does a step that is left. The
 *   Board and the Editor have no step line: there it is the open tab.
 * - After a click on any other control it goes nowhere: the browser keeps the place for the next Tab, and Space goes on
 *   scrolling the page.
 * - By keyboard, one key press too many must do no harm. A control that is only off now hands on to its pair (`data-pair`:
 *   Move up for Move down, Longer for Shorter). A Remove that was pressed and went with its row leads to the next row's.
 *   Everything else leads to what is around it, the row, the group or the card, which no key works: Tab goes on in it.
 * A control that is only off while a change is saved gets the focus back. A button that hands the focus on itself
 * (`useFocusHandOn`) goes first, and an open modal dialog keeps its own Tab stops, so nothing behind it is taken.
 */
import { useEffect, useRef, type RefObject } from "react";

interface Held {
  el: HTMLElement;
  modal: Element | null;
  /** What had the focus before the dialog around `el` opened. */
  opener: Held | null;
  /** Where a control that was taken out of the page stood: in `part`, after `before`; `row` is what went with it. */
  gap: { part: Node; before: Node | null; row: Element } | null;
}

/** The buttons that start a step's work. */
const STARTS_WORK = "[data-starts-work], .project-shell__do-rest";
/** What holds controls that belong together, and is none itself. */
const AROUND = "li, tr, section, article, fieldset, details, [role='group'], [role='region'], [role='list']";
const TYPED = "textarea, select, input:not([type='checkbox'], [type='radio'])";

const isOff = (el: HTMLElement) => !el.isConnected || el.matches(":disabled");
const isShown = (el: HTMLElement) => (el.checkVisibility ? el.checkVisibility() : el.getClientRects().length > 0);
const works = (el: HTMLElement) => !isOff(el) && el.tabIndex >= 0 && isShown(el);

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

/** The other one of two that belong together, while the lost one is only off. */
function pairOf({ el, gap }: Held): HTMLElement | null {
  if (gap || !el.dataset.pair) return null;
  return [...el.parentElement!.querySelectorAll<HTMLElement>(`[data-pair="${el.dataset.pair}"]`)].find((c) => c !== el && works(c)) ?? null;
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
    if (same && works(same)) return same;
  }
  return null;
}

/** The smallest part of the page around the lost control that holds more than it; null when that is a whole step (`ends`). */
function around({ el, gap }: Held, ends: (part: Element) => boolean): HTMLElement | null {
  for (let part = gap ? (gap.part as HTMLElement) : el.parentElement; part && !ends(part); part = part.parentElement) {
    if (part.matches(AROUND) && part.tabIndex < 0 && isShown(part)) return part;
  }
  return null;
}

export function useKeptFocus(root: RefObject<HTMLElement>, { saving, open }: { saving: boolean; open: boolean }) {
  const last = useRef<Held | null>(null);
  /** The key pressed last and where, or null after a click. */
  const key = useRef<{ press: boolean; on: EventTarget | null } | null>(null);
  const handedOn = useRef(false);
  const now = useRef({ saving });
  now.current.saving = saving;

  const take = useRef((target: HTMLElement, stay: boolean) => {
    target.focus({ preventScroll: stay });
    handedOn.current = true;
  }).current;

  const toStep = useRef((stay: boolean) => {
    const target = root.current?.querySelector<HTMLElement>(".stage-rail__message") ?? root.current?.querySelector<HTMLElement>(".project-shell__panel");
    if (!target) return;
    target.tabIndex = -1;
    take(target, stay);
  }).current;

  const settle = useRef(() => {
    let lost = last.current;
    if (!lost || now.current.saving) return;
    const active = document.activeElement;
    if (active && active !== document.body && active !== lost.el) return; // it went on by itself
    const byKey = key.current !== null;
    if (isOff(lost.el) && lost.modal) {
      if (lost.modal.isConnected) return;
      // The dialog closed and could not give the focus back: its opener is off, or gone with what the dialog removed.
      while (lost?.modal && !lost.modal.isConnected) lost = lost.opener;
      if (!lost) return toStep(!byKey);
    }
    if (!isOff(lost.el)) {
      if (active !== lost.el && (byKey || lost.el.matches(TYPED))) lost.el.focus({ preventScroll: true });
      return;
    }
    // Only a keyboard user is taken to the step line; after a click the page stays where it is.
    if (lost.el.matches(STARTS_WORK)) return toStep(!byKey);
    const message = root.current?.querySelector(".stage-rail__message") ?? null;
    const place = around(lost, (part) => part === root.current || part.matches(".project-shell__panel")
      || part.closest(".stage-rail__panel") !== null || part.contains(message ?? root.current));
    if (!byKey && (place || !lost.gap)) {
      last.current = null;
      return;
    }
    const pressed = key.current?.press && key.current.on === lost.el;
    const control = pairOf(lost) ?? (pressed ? sameInNextRow(lost) : null);
    if (control) return take(control, false);
    if (!place) return toStep(!byKey);
    place.tabIndex = -1;
    take(place, true);
  }).current;

  useEffect(() => {
    const host = root.current;
    if (!host) return;
    const hold = (el: HTMLElement) => {
      const from = last.current;
      const modal = el.closest('[aria-modal="true"]');
      last.current = host.contains(el)
        ? { el, modal, opener: modal && from ? (from.modal === modal ? from.opener : from) : null, gap: null }
        : null;
    };
    const onFocus = (event: FocusEvent) => hold(event.target as HTMLElement);
    // Left on purpose (a click on the page, Escape in a field): nothing to give back. Told apart once React is done.
    const onBlur = (event: FocusEvent) => {
      // To another control: held already now, since a field that saves as it is left can switch that control off first.
      if (event.relatedTarget) return hold(event.relatedTarget as HTMLElement);
      const left = last.current;
      queueMicrotask(() => {
        if (left && last.current === left && !isOff(left.el)) last.current = null;
      });
    };
    const onPointer = () => { key.current = null; };
    // A key held down on Shorter or Remove must not go on to work the control that took over from it.
    const onKey = (event: KeyboardEvent) => {
      const press = event.key === "Enter" || event.key === " ";
      if (!event.repeat) {
        handedOn.current = false;
        key.current = { press, on: event.target };
      } else if (handedOn.current && press) event.preventDefault();
    };
    const watch = new MutationObserver((records) => {
      follow(last.current, records);
      if (last.current && isOff(last.current.el)) queueMicrotask(settle);
    });
    watch.observe(host, { subtree: true, childList: true, attributes: true, attributeFilter: ["disabled"] });
    document.addEventListener("focusin", onFocus);
    document.addEventListener("pointerdown", onPointer, true);
    document.addEventListener("keydown", onKey, true);
    host.addEventListener("focusout", onBlur);
    return () => {
      watch.disconnect();
      document.removeEventListener("focusin", onFocus);
      document.removeEventListener("pointerdown", onPointer, true);
      document.removeEventListener("keydown", onKey, true);
      host.removeEventListener("focusout", onBlur);
    };
  }, [root, settle]);

  useEffect(() => {
    if (!saving) queueMicrotask(settle); // after the watch has told what the save took out of the page
  }, [saving, settle]);

  // Opened with Start or from a card, both gone with the list: the project starts at its step line, not at the body.
  useEffect(() => {
    if (open && document.activeElement === document.body && navigator.userActivation?.hasBeenActive) toStep(false);
  }, [open, toStep]);
}
