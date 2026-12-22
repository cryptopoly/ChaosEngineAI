/**
 * Says that the chosen model's engine is missing, for an engine without an install banner of its own, with the Install
 * button for stable-diffusion.cpp (D0297). Every screen that needs it shows this notice: both Studios, the rows of both
 * Models pages, the upscaler and a film's models.
 */
import { useTranslation } from "react-i18next";
import { useSdcppInstall } from "../hooks/useSdcppInstall";
import type { EngineMissing } from "../types";
import { SdcppInstaller } from "./SdcppInstaller";
import { engineBlockedText, engineComesWithText, engineMissingText } from "./studio/engineText";

/** mflux, LTX-2.3 and mlx-video have a banner with an Install button in their Studio. */
const HAS_OWN_BANNER: ReadonlySet<string> = new Set(["mflux", "ltx2-mlx", "mlx-video"]);

/** The Install button, where the app can install the engine. ``quiet``: only while an install runs or after it failed. */
function EngineInstaller({ quiet = false }: { quiet?: boolean }) {
  const installer = useSdcppInstall();
  const phase = installer.status?.job.phase;
  if (quiet && !installer.status?.job.running && phase !== "error" && phase !== "cancelled") return null;
  return <SdcppInstaller installer={installer} />;
}

const canInstallHere = (gap: EngineMissing) => gap.engine === "sdcpp" && gap.installable;

/** ``text`` replaces the sentence where "this model" would be unclear (the upscaler, a film's Automatic). */
export function EngineMissingNotice({ gap, text }: { gap: EngineMissing | null | undefined; text?: string }) {
  useTranslation("studio");
  if (!gap || HAS_OWN_BANNER.has(gap.engine)) return null;
  return (
    <div className="callout warning engine-missing">
      <p role="status">{text ?? engineMissingText(gap)}</p>
      {canInstallHere(gap) ? <EngineInstaller /> : null}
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

/** The same in full, in a row's details. The Install button is for a model on the disk: a download brings its engine. */
export function EngineMissingDetail({ gap, installed }: { gap: EngineMissing | null | undefined; installed: boolean }) {
  useTranslation("studio");
  if (!gap) return null;
  return (
    <>
      <p className="models-card__note">{(installed ? null : engineComesWithText(gap)) ?? engineMissingText(gap)}</p>
      {canInstallHere(gap) ? <EngineInstaller quiet={!installed} /> : null}
    </>
  );
}
