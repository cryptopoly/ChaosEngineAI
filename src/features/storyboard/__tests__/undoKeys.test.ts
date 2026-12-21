import { describe, expect, it } from "vitest";
import { opPhrase, redoTitle, takesText, undoKeyAction, undoTitle } from "../undoKeys";

const t = ((_key: string, options: { defaultValue: string; what?: string }) =>
  options.defaultValue.replace("{what}", options.what ?? "")) as never;

/** A stand-in element: what `takesText` and the dialog check read. */
function el(tag: string, extra: { type?: string; editable?: boolean; inDialog?: boolean } = {}) {
  return { tagName: tag, type: extra.type, isContentEditable: Boolean(extra.editable), closest: () => (extra.inDialog ? {} : null) } as unknown as EventTarget;
}

const press = (over: Partial<Parameters<typeof undoKeyAction>[0]> = {}) =>
  undoKeyAction({ key: "z", meta: true, ctrl: false, shift: false, alt: false, composing: false, target: el("BUTTON"), handled: false, ...over });

describe("undo keys (STUDIO-14)", () => {
  it("Cmd/Ctrl+Z undoes, with Shift or Ctrl+Y it redoes", () => {
    expect(press()).toBe("undo");
    expect(press({ meta: false, ctrl: true })).toBe("undo");
    expect(press({ shift: true, key: "Z" })).toBe("redo");
    expect(press({ meta: false, ctrl: true, key: "y" })).toBe("redo");
    expect(press({ meta: false })).toBeNull();
    expect(press({ key: "x" })).toBeNull();
  });

  it("leaves text fields, input methods, dialogs and handled keys alone", () => {
    expect(press({ target: el("INPUT", { type: "text" }) })).toBeNull();
    expect(press({ target: el("TEXTAREA") })).toBeNull();
    expect(press({ target: el("DIV", { editable: true }) })).toBeNull();
    expect(press({ target: el("INPUT", { type: "checkbox" }) })).toBe("undo");
    expect(press({ composing: true })).toBeNull();
    expect(press({ key: "Process" })).toBeNull();
    expect(press({ target: el("BUTTON", { inDialog: true }) })).toBeNull();
    expect(press({ handled: true })).toBeNull();
    expect(press({ target: null })).toBe("undo");
    expect(takesText(el("SELECT"))).toBe(true);
  });

  it("names what Undo and Redo would change", () => {
    expect(undoTitle(t, "remove_shot")).toBe("Undo: remove a shot");
    expect(redoTitle(t, "reorder")).toBe("Redo: change the shot order");
    expect(undoTitle(t, "something_new")).toBe("Undo the last change");
    expect(opPhrase(t, null)).toBeNull();
  });
});
