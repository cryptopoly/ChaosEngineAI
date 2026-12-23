/**
 * Says that the chosen model's engine is missing, for an engine without an install banner of its own, with the Install
 * button for stable-diffusion.cpp (D0297). Every screen that needs it shows this notice: both Studios, the rows of both
 * Models pages, the upscaler and a film's models.
 */
import { useTranslation } from "react-i18next";
import { useFocusHandOn } from "../hooks/useFocusHandOn";
import { recheckSdcpp, useSdcppCheck, useSdcppInstall } from "../hooks/useSdcppInstall";
import type { EngineMissing } from "../types";
import { SdcppInstaller, SdcppUnusable } from "./SdcppInstaller";
import { engineBlockedText, engineComesWithText, engineMissingText } from "./studio/engineText";

/** mflux, LTX-2.3 and mlx-video have a banner with an Install button in their Studio. */
export const HAS_OWN_BANNER: ReadonlySet<string> = new Set(["mflux", "ltx2-mlx", "mlx-video"]);

/** Which build is there and cannot be used, and the Install button where the app can install one. After the install
 * nothing, until the screen's own data is up to date; if that still misses the engine, a way to check again. ``quiet``:
 * only while an install runs or after it failed. */
export function SdcppHelp({ gap, quiet = false, secondary }: { gap: EngineMissing; quiet?: boolean; secondary?: boolean }) {
  const { t } = useTranslation("studio");
  const installer = useSdcppInstall();
  const check = useSdcppCheck(gap);
  const handOn = useFocusHandOn();
  const { status } = installer;
  if (check === "checking") return null;
  if (check === "still") {
    return (
      <div className="button-row">
        <button ref={handOn} type="button" className="secondary-button" onClick={recheckSdcpp}>{t("engineMissing.checkAgain", { defaultValue: "Check again" })}</button>
      </div>
    );
  }
  if (!status || (quiet && !status.job.running && status.job.phase !== "error" && status.job.phase !== "cancelled")) return null;
  return (
    <>
      <SdcppUnusable status={status} />
      {gap.installable ? <SdcppInstaller installer={installer} secondary={secondary} /> : null}
    </>
  );
}

/** ``text`` replaces the sentence where "this model" would be unclear (the upscaler, a film's Automatic). ``quiet``: a
 * plain line for a model that is not the one in use, instead of a warning. */
export function EngineMissingNotice({ gap, text, quiet = false }: { gap: EngineMissing | null | undefined; text?: string; quiet?: boolean }) {
  useTranslation("studio");
  const check = useSdcppCheck(gap);
  if (!gap || HAS_OWN_BANNER.has(gap.engine)) return null;
  return (
    <div className={`${quiet ? "muted-text" : "callout warning"} engine-missing`}>
      <p role="status">{(check ? null : text) ?? engineMissingText(gap, check)}</p>
      {gap.engine === "sdcpp" ? <SdcppHelp gap={gap} secondary={quiet} /> : null}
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

/** The same in full, in a row's details. The Install button is for a model on the disk: a download brings its engine.
 * ``tooLarge``: the model takes more than all the memory of this computer, so no engine is offered for it; the row says
 * that it will not fit. */
export function EngineMissingDetail({ gap, installed, tooLarge = false }: { gap: EngineMissing | null | undefined; installed: boolean; tooLarge?: boolean }) {
  useTranslation("studio");
  const check = useSdcppCheck(gap);
  if (!gap || (tooLarge && installed)) return null;
  return (
    <>
      <p className="models-card__note" role="status">{(installed || check ? null : engineComesWithText(gap)) ?? engineMissingText(gap, check)}</p>
      {gap.engine === "sdcpp" && !tooLarge ? <SdcppHelp gap={gap} quiet={!installed} /> : null}
    </>
  );
}
