/**
 * The count under a long text field near its limit, and what a paste over the limit left out (SF-15): the browser cuts
 * such a paste without a word. Spread `field` on the textarea and put `notice` under it.
 */
import { useEffect, useId, useState, type ClipboardEvent, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import "./textLimit.css";

/** How full the field is when the count comes up. */
const NEAR = 0.9;

/** How many characters a paste into `el` loses with room for `max`. */
export function charactersLost(el: Pick<HTMLTextAreaElement, "value" | "selectionStart" | "selectionEnd">, pasted: string, max: number): number {
  const kept = el.value.length - (el.selectionEnd - el.selectionStart);
  return Math.max(0, kept + pasted.replace(/\r\n?/g, "\n").length - max);
}

export function useTextLimit(text: string, max: number): {
  field: { maxLength: number; onPaste: (event: ClipboardEvent<HTMLTextAreaElement>) => void };
  noticeId: string;
  notice: ReactNode;
} {
  const { t } = useTranslation("studio");
  const noticeId = useId();
  const [lost, setLost] = useState(0);
  const near = text.length >= max * NEAR;
  const full = text.length >= max;
  const cut = lost > 0 && full;
  useEffect(() => {
    if (!full) setLost(0); // shortened: typed up to the limit again, nothing is lost
  }, [full]);
  return {
    field: {
      maxLength: max,
      onPaste: (event) => setLost(charactersLost(event.currentTarget, event.clipboardData.getData("text/plain"), max)),
    },
    noticeId,
    // There from the start, so a screen reader hears the words when they come.
    notice: (
      <span id={noticeId} role="status" className={near ? `text-limit${cut ? " is-cut" : ""}` : "sr-only"}>
        {!near ? null : cut
          ? t("filmSteps.limit.cut", {
            defaultValue: "The pasted text was too long: {n, plural, one {the last character was} other {the last {n, number} characters were}} left out. {max, number} fit here.",
            n: lost, max,
          })
          : t("filmSteps.limit.count", { defaultValue: "{n, number} of {max, number} characters", n: text.length, max })}
      </span>
    ),
  };
}
