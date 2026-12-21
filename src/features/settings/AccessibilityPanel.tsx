/**
 * Accessibility option (Settings > General > Appearance): stronger borders on fields and buttons.
 *
 * The saved setting is `strongControlBorders` (on by default). App.tsx mirrors it onto
 * `<html data-strong-borders>`; this row also sets the attribute when the box is ticked so the
 * look changes at once, then saves through `updateSettings`.
 */

import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { updateSettings } from "../../api";
import { SaveNote, useSaveNotes } from "./saveNote";

/** Strong borders are on unless the page has been switched off. */
export function readStrongBorders(): boolean {
  return typeof document === "undefined" || document.documentElement.dataset.strongBorders !== "off";
}

export async function saveStrongBorders(on: boolean): Promise<void> {
  if (typeof document !== "undefined") {
    if (on) delete document.documentElement.dataset.strongBorders;
    else document.documentElement.dataset.strongBorders = "off";
  }
  await updateSettings({ strongControlBorders: on });
}

/** A checkbox row like the other Appearance options (SHELL-9: it was an "On" button acting as a switch). */
export function StrongBordersRow() {
  const { t } = useTranslation("common");
  const [on, setOn] = useState(readStrongBorders);
  const { notes, run } = useSaveNotes();

  // The saved value reaches the page after the workspace loads (App.tsx), so follow the attribute.
  useEffect(() => {
    const sync = () => setOn(readStrongBorders());
    const observer = new MutationObserver(sync);
    sync();
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ["data-strong-borders"] });
    return () => observer.disconnect();
  }, []);

  const change = (next: boolean) => {
    setOn(next);
    void run("strongBorders", () => saveStrongBorders(next));
  };

  return (
    <>
      <label className="check-row">
        <input
          type="checkbox"
          checked={on}
          data-testid="strong-borders-switch"
          onChange={(event) => change(event.target.checked)}
        />
        {t("accessibilityPanel.strongBorders", { defaultValue: "Stronger borders on fields and buttons" })}
      </label>
      <SaveNote state={notes.strongBorders} />
      <p className="help-text">
        {t("accessibilityPanel.note", {
          defaultValue: "Outlines inputs and buttons with a higher-contrast line so they are easier to see. Applies immediately.",
        })}
      </p>
    </>
  );
}
