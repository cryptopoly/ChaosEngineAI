import type { TFunction } from "i18next";
import { fitLabel, fitTooltip, type Fit } from "../../../components/models";
import { appConfirm } from "../../../utils/appConfirm";
import { guardClicks } from "../../../utils/clickGuard";
import { gbText } from "./hubData";

/** Why this computer is not expected to run the size ("Won't fit. Needs about 53 GB of 22 GB..."), or null when it
 * is, or when nobody can tell (SC-13). */
export function unfitReason(fit: Fit | null, t: TFunction<"library">): string | null {
  if (fit?.status !== "wont-fit" && fit?.status !== "unknown") return null;
  return [`${fitLabel(fit, t)}.`, ...fitTooltip(fit, t).split("\n").filter(Boolean)].join(" ");
}

/** Downloads at once when the size may run here; otherwise says why it will not and asks first. */
export async function downloadIfWanted(
  item: { name: string; size: string; fit: Fit | null; freeBytes?: number | null },
  t: TFunction<"library">,
  download: () => void,
): Promise<void> {
  const reason = unfitReason(item.fit, t);
  const wanted = !reason || await appConfirm(
    item.freeBytes == null
      ? t("models.hub.unfit.body", { defaultValue: "{reason}\n\nThe download takes {size} of disk space.", reason, size: item.size })
      : t("models.hub.unfit.bodyFree", {
          defaultValue: "{reason}\n\nThe download takes {size} of disk space; {free} is free.", reason, size: item.size, free: gbText(item.freeBytes),
        }),
    {
      title: t("models.hub.unfit.title", { defaultValue: "Download {name} anyway?", name: item.name }),
      confirmLabel: t("models.hub.unfit.confirm", { defaultValue: "Download anyway" }),
    },
  );
  if (!wanted) return;
  if (reason) guardClicks(); // the question is gone, and a second click would hit what was under it
  download();
}
