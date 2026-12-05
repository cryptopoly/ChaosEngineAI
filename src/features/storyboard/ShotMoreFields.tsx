/**
 * The shot editor's "More" group (D0178): seed, shot sound level (and the clip sound switch under a song), trim in,
 * trim out and speed, closed by default with a summary of what is set, an "N changed" mark and Reset. Reset puts the
 * draft back to a new shot's values; Save changes still writes them.
 */
import { useTranslation } from "react-i18next";
import { Disclosure } from "../../components/Disclosure";
import { summaryLine } from "../../components/studioSummary";
import type { StoryboardProject } from "../../types";
import { clipSoundDraftOn, clipSoundDraftValue, hasSong } from "./mixer/clipSound";
import { shotMoreChanged, shotMoreDefaults, shotMoreReset } from "./shotMoreLogic";
import type { ShotDraft } from "./storyboardLogic";

export interface ShotMoreFieldsProps {
  project: StoryboardProject;
  draft: ShotDraft;
  onChange: (draft: (current: ShotDraft) => ShotDraft) => void;
}

export function ShotMoreFields({ project, draft, onChange }: ShotMoreFieldsProps) {
  const { t } = useTranslation("studio");
  const song = hasSong(project);
  const defaults = shotMoreDefaults(project);
  const set = <K extends keyof ShotDraft>(key: K, value: ShotDraft[K]) => onChange((current) => ({ ...current, [key]: value }));
  const trimmed = (draft.trimIn.trim() !== "" && Number(draft.trimIn) !== 0) || draft.trimOut.trim() !== "";
  const summary = summaryLine([
    draft.seed.trim()
      ? t("board.editor.moreSeed", { defaultValue: "Seed {seed}", seed: draft.seed.trim() })
      : t("board.editor.moreSeedRandom", { defaultValue: "Random seed" }),
    song && !clipSoundDraftOn(draft.nativeSoundDb)
      ? t("board.editor.moreMuted", { defaultValue: "Clip sound muted" })
      : t("board.editor.moreSound", { defaultValue: "Sound {db} dB", db: draft.nativeSoundDb.trim() || "0" }),
    trimmed
      ? draft.trimOut.trim()
        ? t("board.editor.moreTrim", { defaultValue: "Trim {start} to {end} s", start: draft.trimIn.trim() || "0", end: draft.trimOut.trim() })
        : t("board.editor.moreTrimEnd", { defaultValue: "Trim from {start} s", start: draft.trimIn.trim() || "0" })
      : null,
    draft.speed.trim() !== "" && Number(draft.speed) !== 1
      ? t("board.editor.moreSpeed", { defaultValue: "Speed {speed}×", speed: draft.speed.trim() })
      : null,
  ]);

  return (
    <Disclosure
      id="shot-more"
      title={t("board.editor.more", { defaultValue: "More" })}
      summary={summary}
      changed={shotMoreChanged(draft, defaults)}
      onReset={() => onChange((current) => shotMoreReset(current, defaults))}
    >
      <div className="shot-editor__grid">
        <label className="control-stack">
          <span className="eyebrow">{t("board.editor.seed", { defaultValue: "Seed" })}</span>
          <input
            className="text-input"
            type="number"
            min={0}
            step={1}
            value={draft.seed}
            placeholder={t("board.editor.seedRandom", { defaultValue: "Random" })}
            onChange={(e) => set("seed", e.target.value)}
          />
        </label>
        <label className="control-stack">
          <span className="eyebrow">{t("board.editor.nativeSound", { defaultValue: "Shot sound level (dB)" })}</span>
          <input className="text-input" type="number" min={-60} max={12} step={1} value={draft.nativeSoundDb} onChange={(e) => set("nativeSoundDb", e.target.value)} />
        </label>
        {song ? (
          <label className="check-row">
            <input
              type="checkbox"
              role="switch"
              checked={clipSoundDraftOn(draft.nativeSoundDb)}
              onChange={(e) => set("nativeSoundDb", clipSoundDraftValue(e.target.checked))}
            />
            <span>
              {t("board.editor.clipSound", { defaultValue: "Let clip sound play" })}{" "}
              <span className="muted-text">
                {clipSoundDraftOn(draft.nativeSoundDb)
                  ? t("board.editor.clipSoundOn", { defaultValue: "This clip's own sound plays over the song." })
                  : t("board.editor.clipSoundOff", { defaultValue: "Muted under the song." })}
              </span>
            </span>
          </label>
        ) : null}
        <label className="control-stack">
          <span className="eyebrow">{t("board.editor.trimIn", { defaultValue: "Trim in (s)" })}</span>
          <input className="text-input" type="number" min={0} step={0.1} value={draft.trimIn} onChange={(e) => set("trimIn", e.target.value)} />
        </label>
        <label className="control-stack">
          <span className="eyebrow">{t("board.editor.trimOut", { defaultValue: "Trim out (s)" })}</span>
          <input
            className="text-input"
            type="number"
            min={0}
            step={0.1}
            value={draft.trimOut}
            placeholder={t("board.editor.trimOutEnd", { defaultValue: "End of take" })}
            onChange={(e) => set("trimOut", e.target.value)}
          />
        </label>
        <label className="control-stack">
          <span className="eyebrow">{t("board.editor.speed", { defaultValue: "Speed" })}</span>
          <input className="text-input" type="number" min={0.25} max={4} step={0.25} value={draft.speed} onChange={(e) => set("speed", e.target.value)} />
        </label>
      </div>
    </Disclosure>
  );
}
