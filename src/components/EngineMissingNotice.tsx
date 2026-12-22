/**
 * Says that the chosen model's engine is missing, for an engine without an install banner of its own.
 *
 * D0297: an Install button for stable-diffusion.cpp goes here, under the sentence, and nowhere else: every screen
 * that needs it shows this notice (both Studios, the rows of both Models pages, the upscaler).
 */
import { useTranslation } from "react-i18next";
import type { EngineMissing } from "../types";
import { engineBlockedText, engineComesWithText, engineMissingText } from "./studio/engineText";

/** mflux, LTX-2.3 and mlx-video have a banner with an Install button in their Studio. */
export const HAS_OWN_BANNER: ReadonlySet<string> = new Set(["mflux", "ltx2-mlx", "mlx-video"]);

/** The upscaler's engine, for its dialog: the status it reads says only that the engine is missing. */
export const UPSCALER_ENGINE: EngineMissing = {
  engine: "sdcpp", name: "stable-diffusion.cpp", installable: false, downloadGb: null, message: "",
};

/** ``text`` replaces the sentence where "this model" would be unclear (the upscaler). */
export function EngineMissingNotice({ gap, text }: { gap: EngineMissing | null | undefined; text?: string }) {
  useTranslation("studio");
  if (!gap || HAS_OWN_BANNER.has(gap.engine)) return null;
  return (
    <div className="callout warning engine-missing" role="status">
      <p>{text ?? engineMissingText(gap)}</p>
    </div>
  );
}

/** The mark on a Models page row: what the row lacks, or what its download brings. */
export function EngineMissingBadge({ gap, installed }: { gap: EngineMissing | null | undefined; installed: boolean }) {
  const { t } = useTranslation("studio");
  if (!gap) return null;
  const blocked = engineBlockedText(gap);
  return (
    <span className={`badge ${blocked ? "warning" : "muted"}`} data-engine-missing={gap.engine} title={blocked ?? engineMissingText(gap)}>
      {blocked || installed
        ? t("engineMissing.needs", { engine: gap.name, defaultValue: "Needs {engine}" })
        : t("engineMissing.alsoInstalls", { engine: gap.name, defaultValue: "Also installs {engine}" })}
    </span>
  );
}

/** The same in full, in a row's details. */
export function EngineMissingDetail({ gap, installed }: { gap: EngineMissing | null | undefined; installed: boolean }) {
  useTranslation("studio");
  if (!gap) return null;
  return <p className="models-card__note">{(installed ? null : engineComesWithText(gap)) ?? engineMissingText(gap)}</p>;
}
