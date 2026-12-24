/**
 * The Export tab's settings, above the Export button (B1533 m11): the film's shape (set on Overview, changed here only on asking), upscale and how to scale up, and the
 * loudness target; then "Captions and extras", a closed group with a summary line, holding the AI label (D-34), the
 * caption files and the audio lanes. Moved out of `ExportPanel`, which re-exports `AiLabelNotice`.
 */
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { Disclosure } from "../../../components/Disclosure";
import { summaryLine } from "../../../components/studioSummary";
import type { StoryboardExportPreset, StoryboardProject, StoryboardUpscale } from "../../../types";
import { UPSCALES, upscaleSize } from "../formatLogic";
import type { SaveResult } from "../unsavedText";
import { useUnsavedText } from "../useUnsavedText";
import { shapeUse } from "../../../utils/shapeUse";
import { EXPORT_PRESET_ORDER, LOUDNESS_SUGGESTED, aiLabelState, exportSize, parseLoudness, type CaptionsExportChange } from "./mixerLogic";
import { UPSCALE_METHODS, upscaleMethodNote, type UpscaleMethod } from "./upscaleMethod";

// ---- AI label ----
export interface AiLabelNoticeProps {
  metadata: boolean;
  /** A cloned voice is in the project: the tag cannot be turned off. */
  forced: boolean;
  /** Nothing in the film was generated: the export has no tag, whatever the switch says (VID-06). */
  own?: boolean;
  disabled?: boolean;
  onChange: (change: { metadata?: boolean }) => void;
}

export function AiLabelNotice({ metadata, forced, own, disabled, onChange }: AiLabelNoticeProps) {
  const { t } = useTranslation("studio");
  return (
    <fieldset className="ai-label-notice">
      <legend className="eyebrow">{t("aiLabel.title", { defaultValue: "AI label" })}</legend>
      <label
        className="check-row"
        title={t("aiLabel.metadataTitle", {
          defaultValue: "A machine-readable tag in the MP4 metadata. It holds no prompts or folder names.",
        })}
      >
        <input
          type="checkbox"
          role="switch"
          checked={metadata}
          disabled={disabled || forced}
          onChange={(event) => onChange({ metadata: event.target.checked })}
        />
        {t("aiLabel.metadata", { defaultValue: "Add a machine-readable AI tag" })}
      </label>
      {forced ? (
        <p className="muted-text ai-label-notice__reason">
          {t("aiLabel.forced", { defaultValue: "This project uses a cloned voice, so the AI tag is always written." })}
        </p>
      ) : own && metadata ? (
        <p className="muted-text ai-label-notice__reason">
          {t("ownFilm.noTag", { defaultValue: "Nothing in this film was generated, so no AI tag is written." })}
        </p>
      ) : null}
    </fieldset>
  );
}

// ---- loudness ----
function LoudnessField({ value, disabled, onCommit }: { value: number | null; disabled: boolean; onCommit: (lufs: number | null) => SaveResult }) {
  const { t } = useTranslation("studio");
  const [text, setText] = useState(value == null ? "" : String(value));
  useEffect(() => setText(value == null ? "" : String(value)), [value]);
  const unsaved = useUnsavedText("export:loudness", {
    text,
    saved: value == null ? "" : String(value),
    dirty: text !== (value == null ? "" : String(value)),
    send: (typed) => onCommit(typed === "" ? null : Number(typed)),
    restore: setText,
  });
  const commit = () => {
    const parsed = parseLoudness(text);
    if (parsed === undefined) {
      setText(value == null ? "" : String(value));
      return;
    }
    setText(parsed == null ? "" : String(parsed));
    if (parsed !== value) unsaved.save(parsed == null ? "" : String(parsed));
  };
  return (
    <>
      <label className="export-panel__loudness">
        <span className="eyebrow">{t("mixer.export.loudness", { defaultValue: "Loudness target" })}</span>
        <span className="clip-inspector__number">
          <input
            className="text-input"
            type="number"
            min={-40}
            max={-5}
            step={0.5}
            value={text}
            disabled={disabled}
            placeholder={t("mixer.export.loudnessOff", { defaultValue: "Off" })}
            onChange={(event) => setText(event.target.value)}
            onBlur={commit}
            onKeyDown={(event) => {
              if (event.key === "Enter") {
                event.preventDefault();
                commit();
              }
            }}
          />
          <span aria-hidden="true">LUFS</span>
        </span>
        <span className="muted-text export-panel__hint">
          {t("mixer.export.loudnessHint", {
            defaultValue: "{target} LUFS suits web video. Empty leaves the mix as it is.",
            target: LOUDNESS_SUGGESTED,
          })}
        </span>
      </label>
      {unsaved.notice}
    </>
  );
}

// ---- shape, upscale and loudness ----
export interface ExportFormatSettingsProps {
  project: StoryboardProject;
  disabled: boolean;
  onPreset: (preset: StoryboardExportPreset) => void;
  onUpscale: (upscale: StoryboardUpscale) => void;
  upscaleMethod?: UpscaleMethod;
  onUpscaleMethod?: (method: UpscaleMethod) => void;
  upscaleAddonInstalled?: boolean | null;
  onOpenUpscaleTab?: () => void;
  onLoudness: (lufs: number | null) => SaveResult;
}

export function ExportFormatSettings(props: ExportFormatSettingsProps) {
  const { project, disabled } = props;
  const { t } = useTranslation("studio");
  const [reshape, setReshape] = useState(false);
  const preset = project.defaults.exportPreset;
  const size = exportSize(project.defaults, preset);
  const names: Record<StoryboardExportPreset, string> = {
    "16:9": t("mixer.export.preset.landscape", { defaultValue: "16:9" }),
    "9:16": t("mixer.export.preset.portrait", { defaultValue: "9:16" }),
    "1:1": t("mixer.export.preset.square", { defaultValue: "1:1" }),
    "4:5": "4:5",
    "3:4": "3:4",
  };
  const shapeWords = {
    shape: shapeUse(t, preset) ? `${names[preset]} ${shapeUse(t, preset)}` : names[preset],
    width: size.width,
    height: size.height,
  };
  const upscale = project.export.upscale;
  const target = upscaleSize(preset, upscale, size);
  const upscaleNames: Record<StoryboardUpscale, string> = {
    none: t("mixer.export.upscaleNone", { defaultValue: "Same size" }),
    "1440p": t("mixer.export.upscale1440", { defaultValue: "1440p" }),
    "2160p": t("mixer.export.upscale2160", { defaultValue: "2160p (4K)" }),
  };
  const method = props.upscaleMethod ?? "lanczos";
  const methodNote = upscaleMethodNote(upscale, method, props.upscaleAddonInstalled ?? null);
  const methodNames: Record<UpscaleMethod, string> = {
    fast: t("mixer.export.methodSharp", { defaultValue: "Sharper (AI, needs the Upscale add-on)" }),
    lanczos: t("mixer.export.methodStandard", { defaultValue: "Standard stretch" }),
  };

  return (
    <div className="export-panel__row">
      <div className="export-panel__shapes">
        {/* The shape was set on Overview: said here, and changed only on asking (B1533 m11). */}
        <span className="eyebrow">{t("mixer.export.shape", { defaultValue: "Shape" })}</span>
        <p className="muted-text export-panel__hint">
          {project.editor
            ? t("filmSteps.export.ownFilesShape", { defaultValue: "{shape} · {width} × {height} px. The shape of this film is set here.", ...shapeWords })
            : t("mixer.export.shapeLine", { defaultValue: "{shape} · {width} × {height} px, as set on Overview.", ...shapeWords })}{" "}
          {!reshape ? (
            <button type="button" className="mixer__link" disabled={disabled} onClick={() => setReshape(true)}>
              {t("mixer.export.changeShape", { defaultValue: "Export in another shape" })}
            </button>
          ) : null}
        </p>
        {reshape ? (
          <>
            <div className="preset-row" role="radiogroup" aria-label={t("mixer.export.aspect", { defaultValue: "Aspect ratio" })}>
              {EXPORT_PRESET_ORDER.map((id) => (
                <button
                  key={id}
                  type="button"
                  role="radio"
                  aria-checked={preset === id}
                  aria-label={names[id]}
                  aria-description={shapeUse(t, id) ?? undefined}
                  className={`preset-pill${preset === id ? " active" : ""}`}
                  disabled={disabled}
                  onClick={() => preset !== id && props.onPreset(id)}
                >
                  <span className="preset-pill-label">{names[id]}</span>
                  <span className="preset-pill-sub">{shapeUse(t, id)}</span>
                </button>
              ))}
            </div>
            <p className="callout warning export-panel__reframe">
              {t("mixer.export.reframeWarn", { defaultValue: "Another shape changes the whole film: the shots are reframed at export, not made again, so the edges of each picture are cut or padded." })}
            </p>
          </>
        ) : null}
        <span className="eyebrow">{t("mixer.export.upscale", { defaultValue: "Upscale" })}</span>
        <div className="preset-row" role="radiogroup" aria-label={t("mixer.export.upscale", { defaultValue: "Upscale" })}>
          {UPSCALES.map((id) => (
            <button
              key={id}
              type="button"
              role="radio"
              aria-checked={upscale === id}
              className={`preset-pill${upscale === id ? " active" : ""}`}
              disabled={disabled}
              onClick={() => upscale !== id && props.onUpscale(id)}
            >
              {upscaleNames[id]}
            </button>
          ))}
        </div>
        {upscale !== "none" && props.onUpscaleMethod ? (
          <>
            <span className="eyebrow">{t("mixer.export.method", { defaultValue: "How to scale up" })}</span>
            <div className="preset-row" role="radiogroup" aria-label={t("mixer.export.method", { defaultValue: "How to scale up" })}>
              {UPSCALE_METHODS.map((id) => (
                <button
                  key={id}
                  type="button"
                  role="radio"
                  aria-checked={method === id}
                  className={`preset-pill${method === id ? " active" : ""}`}
                  disabled={disabled}
                  onClick={() => method !== id && props.onUpscaleMethod?.(id)}
                >
                  {methodNames[id]}
                </button>
              ))}
            </div>
            {methodNote === "needs-addon" ? (
              <p className="muted-text export-method__note" role="status">
                <span>
                  {t("mixer.export.methodNeedsAddon", {
                    defaultValue: "The Upscale add-on is not installed, so the export will not start with this choice. Install it, or pick Standard stretch.",
                  })}
                </span>
                {props.onOpenUpscaleTab ? (
                  <button type="button" className="secondary-button" onClick={props.onOpenUpscaleTab}>
                    {t("mixer.export.methodOpenUpscale", { defaultValue: "Open the Upscale tab" })}
                  </button>
                ) : null}
              </p>
            ) : null}
          </>
        ) : null}
        {upscale !== "none" ? (
          <p className="muted-text export-panel__hint">
            {target
              ? t("mixer.export.upscaleNote", {
                  defaultValue: "Upscaled from {fromWidth} × {fromHeight} to {width} × {height} at export. It adds pixels, not detail.",
                  fromWidth: size.width, fromHeight: size.height, width: target.width, height: target.height,
                })
              : t("mixer.export.upscaleSame", { defaultValue: "The film is already this size or larger, so nothing is upscaled." })}
          </p>
        ) : null}
      </div>
      <LoudnessField value={project.export.loudnessLufs} disabled={disabled} onCommit={props.onLoudness} />
    </div>
  );
}

// ---- captions and extras ----
export interface ExportExtrasProps {
  project: StoryboardProject;
  /** Whether anything in the film was generated (the guide's `machineGenerated`). */
  generated?: boolean;
  disabled: boolean;
  onAiLabel: (change: { metadata?: boolean }) => void;
  onCaptionOptions: (change: CaptionsExportChange) => void;
}

export function ExportExtras({ project, generated = true, disabled, onAiLabel, onCaptionOptions }: ExportExtrasProps) {
  const { t } = useTranslation("studio");
  const ai = aiLabelState(project);
  const own = !generated && !ai.forced;
  const { captionsSrt, captionsBurn, stems } = project.export;
  const summary = summaryLine([
    ai.metadata && !own
      ? t("exportTab.extrasAiOn", { defaultValue: "AI tag" })
      : t("exportTab.extrasAiOff", { defaultValue: "No AI tag" }),
    captionsSrt ? t("exportTab.extrasSrt", { defaultValue: "SRT file" }) : null,
    captionsBurn ? t("exportTab.extrasBurn", { defaultValue: "Captions burned in" }) : null,
    !captionsSrt && !captionsBurn ? t("exportTab.extrasNoCaptions", { defaultValue: "No captions" }) : null,
    stems ? t("exportTab.extrasStems", { defaultValue: "Audio lanes as files" }) : null,
  ]);
  return (
    <Disclosure id="export-extras" title={t("exportTab.extrasTitle", { defaultValue: "Captions and extras" })} summary={summary}>
      <div className="export-panel__options">
        <AiLabelNotice metadata={ai.metadata} forced={ai.forced} own={own} disabled={disabled} onChange={onAiLabel} />
        <fieldset className="export-panel__captions" disabled={disabled}>
          <legend className="eyebrow">{t("mixer.captions.label", { defaultValue: "Captions" })}</legend>
          <label className="check-row">
            <input type="checkbox" checked={captionsSrt} onChange={(event) => onCaptionOptions({ srt: event.target.checked })} />{" "}
            {t("mixer.captions.srt", { defaultValue: "SRT file" })}
          </label>
          <label className="check-row">
            <input type="checkbox" checked={captionsBurn} onChange={(event) => onCaptionOptions({ burn: event.target.checked })} />{" "}
            {t("mixer.captions.burnIn", { defaultValue: "Burn in" })}
          </label>
        </fieldset>
        <fieldset className="export-panel__more" disabled={disabled}>
          <legend className="eyebrow">{t("mixer.export.more", { defaultValue: "More" })}</legend>
          <label className="check-row">
            <input type="checkbox" checked={stems} onChange={(event) => onCaptionOptions({ stems: event.target.checked })} />{" "}
            {t("mixer.export.stems", { defaultValue: "Audio lanes as separate files" })}
          </label>
        </fieldset>
      </div>
    </Disclosure>
  );
}
