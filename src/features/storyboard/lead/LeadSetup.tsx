/**
 * Film setup's left side (D0230): the brief and the "Before we start" list. Each line is fine, a warning or a
 * stop; a stop keeps Start off and offers its fix on the line. Start is the main button; "Work by hand instead"
 * leaves the lead idle.
 */
import { useState } from "react";
import { useTranslation } from "react-i18next";
import type { LeadReady } from "../../../api/storyboardLead";
import type { StoryboardProject } from "../../../types";
import { RESOLUTION_ALIAS } from "../formatLogic";
import type { PlanChatDeps } from "../PlanTab";
import type { ProjectAppTab } from "../ProjectShell";
import { suggestedBrief } from "./briefSuggestion";
import { LeadBrief } from "./LeadBrief";
import { MAIN_SIZES, MORE_SIZES, canStart, readyRows, type ReadyRow } from "./leadReady";

export interface LeadSetupProps {
  project: StoryboardProject;
  ready: LeadReady | null;
  chat: PlanChatDeps;
  busy: boolean;
  /** The lead ran before (a stopped thread exists): the button reads Carry on. */
  again: boolean;
  onStart: () => void;
  onByHand: () => void;
  onOpenAppTab?: (tab: ProjectAppTab) => void;
  onUseSize: (resolution: string) => void;
  onUseImageModel: (id: string) => void;
  onSaveBrief: (brief: string) => Promise<boolean>;
}

function Mark({ level }: { level: ReadyRow["level"] }) {
  const path = level === "ok"
    ? <path d="M3.5 8.5l3 3 6-7" />
    : level === "info"
      ? <><circle cx="8" cy="8" r="6.2" /><path d="M8 7.2v4M8 4.8v.4" /></>
      : level === "warn"
        ? <><path d="M8 2.2l6.3 11.3H1.7z" /><path d="M8 6.6v3.2M8 11.6v.3" /></>
        : <><circle cx="8" cy="8" r="6.2" /><path d="M5.6 5.6l4.8 4.8M10.4 5.6l-4.8 4.8" /></>;
  return (
    <svg className={`lead-ready__mark lead-ready__mark--${level}`} viewBox="0 0 16 16" width="16" height="16" fill="none"
      stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {path}
    </svg>
  );
}

const sizeName = (key: string) => RESOLUTION_ALIAS[key as keyof typeof RESOLUTION_ALIAS] ?? key;

export function LeadSetup({ project, ready, chat, busy, again, onStart, onByHand, onOpenAppTab, onUseSize, onUseImageModel, onSaveBrief }: LeadSetupProps) {
  const { t } = useTranslation("studio");
  const [toolsAnyway, setToolsAnyway] = useState(false);
  const [keepSize, setKeepSize] = useState(false);
  const [loading, setLoading] = useState(false);
  const rows = readyRows(ready, {
    loaded: chat.loadedChatModel ?? null,
    supportsTools: chat.loadedSupportsTools ?? null,
    contextTokens: chat.loadedContextTokens ?? null,
    installed: chat.chatModels?.length ?? 0,
  }, toolsAnyway).map((row) => (row.id === "clips" && row.code === "wontfit" && keepSize ? { ...row, level: "warn" as const } : row));
  const startable = canStart(rows, ready);
  const brief = project.plan?.brief?.trim() ?? "";
  const size = sizeName(project.defaults.resolution);
  // 720p, 1080p and 4K always show; another size shows only while the film uses it.
  const sizes: string[] = [...MAIN_SIZES, ...MORE_SIZES.filter((key) => key === project.defaults.resolution)];
  const preferred = chat.chatModels?.find((m) => m.key === chat.preferredChatModel) ?? chat.chatModels?.[0];

  async function load() {
    if (!preferred || !chat.onLoadChatModel) return;
    setLoading(true);
    try {
      await chat.onLoadChatModel(preferred.key);
    } finally {
      setLoading(false);
    }
  }

  function text(row: ReadyRow): string {
    const model = row.line?.model ?? "";
    switch (`${row.id}:${row.code}`) {
      case "lead:ok":
        return t("lead.ready.lead.ok", { defaultValue: "Project lead: {model}. It can use tools.", model: chat.loadedChatModel });
      case "lead:tools-anyway":
        return t("lead.ready.lead.anyway", { defaultValue: "Project lead: {model}. It is not known to use tools, so it may not get far.", model: chat.loadedChatModel });
      case "lead:no-tools":
        return t("lead.ready.lead.noTools", { defaultValue: "{model} is not known to use tools. The lead needs a chat model that can.", model: chat.loadedChatModel });
      case "lead:not-loaded":
        return t("lead.ready.lead.notLoaded", { defaultValue: "No chat model is loaded. The lead is a chat model that works on this computer." });
      case "lead:none-installed":
        return t("lead.ready.lead.none", { defaultValue: "No chat model is installed. The lead is a chat model that works on this computer." });
      case "context:small":
        return t("lead.ready.context", { defaultValue: "The lead's memory for the conversation is small ({tokens} tokens). A long film may need a fresh thread part way.", tokens: chat.loadedContextTokens });
      case "pictures:keeps-look":
        return t("lead.ready.pictures.keeps", { defaultValue: "Pictures: {model}. It keeps a character's look from a cast picture.", model });
      case "pictures:words-only":
        return t("lead.ready.pictures.words", { defaultValue: "Pictures: {model}. It cannot use a cast picture, so a character is described in words and may look different from shot to shot.", model });
      case "pictures:missing":
        return t("lead.ready.pictures.missing", { defaultValue: "No image model is installed. The film needs one for its pictures." });
      case "pictures:not-installed":
        return t("lead.ready.pictures.gone", { defaultValue: "The film's image model ({model}) is not installed.", model });
      case "clips:safe":
      case "clips:unknown":
        return t("lead.ready.clips.ok", { defaultValue: "Clips: {model} at {size}.", model, size });
      case "clips:tight":
        return t("lead.ready.clips.tight", { defaultValue: "Clips: {model} at {size} is tight on this computer. It will be slow.", model, size });
      case "clips:wontfit":
        return t("lead.ready.clips.wontfit", { defaultValue: "{model} cannot make {size} clips on this computer.", model, size });
      case "clips:missing":
        return t("lead.ready.clips.missing", { defaultValue: "No video model is installed. The film needs one for its clips." });
      case "clips:not-installed":
        return t("lead.ready.clips.gone", { defaultValue: "The film's video model ({model}) is not installed.", model });
      case "music:ok":
        return t("lead.ready.music.ok", { defaultValue: "Music: {model}.", model });
      case "music:missing":
        return t("lead.ready.music.missing", { defaultValue: "No music model is installed, so the film will have no music." });
      default:
        return t("lead.ready.rest", { defaultValue: "The lead rests while a render runs, so the render gets the memory." });
    }
  }

  function fix(row: ReadyRow) {
    const open = (tab: ProjectAppTab, label: string) => onOpenAppTab ? (
      <button type="button" className="secondary-button" onClick={() => onOpenAppTab(tab)}>{label}</button>
    ) : null;
    if (row.id === "lead" && row.code === "not-loaded" && preferred && chat.onLoadChatModel) {
      return (
        <button type="button" className="secondary-button" disabled={loading} onClick={() => void load()}>
          {loading
            ? t("lead.ready.fix.loading", { defaultValue: "Loading…" })
            : t("lead.ready.fix.load", { defaultValue: "Load {model}", model: preferred.label })}
        </button>
      );
    }
    if (row.id === "lead" && row.code === "none-installed") return open("chat-models", t("lead.ready.fix.chatModels", { defaultValue: "Open Chat Models" }));
    if (row.id === "lead" && row.code === "no-tools") {
      return (
        <button type="button" className="secondary-button" onClick={() => setToolsAnyway(true)}>
          {t("lead.ready.fix.anyway", { defaultValue: "Try it anyway" })}
        </button>
      );
    }
    if (row.id === "pictures" && row.level === "stop") return open("image-models", t("lead.ready.fix.imageModels", { defaultValue: "Open Image Models" }));
    if (row.id === "clips" && row.code === "wontfit" && !keepSize) {
      return (
        <>
          {row.line?.fitsAt ? (
            <button type="button" className="secondary-button" disabled={busy} onClick={() => onUseSize(row.line!.fitsAt!)}>
              {t("lead.ready.fix.useSize", { defaultValue: "Use {size} (fits)", size: sizeName(row.line.fitsAt) })}
            </button>
          ) : null}
          <button type="button" className="secondary-button" onClick={() => setKeepSize(true)}>
            {t("lead.ready.fix.keepSize", { defaultValue: "Keep {size} anyway", size })}
          </button>
        </>
      );
    }
    if (row.id === "clips" && row.level === "stop") return open("video-models", t("lead.ready.fix.videoModels", { defaultValue: "Open Video Models" }));
    if (row.id === "pictures" && row.code === "words-only" && ready?.lookModels.length) {
      return (
        <label className="lead-ready__pick">
          <span className="sr-only">{t("lead.ready.fix.lookLabel", { defaultValue: "Pick a model that keeps a look" })}</span>
          <select className="text-input" value="" disabled={busy} onChange={(event) => event.target.value && onUseImageModel(event.target.value)}>
            <option value="">{t("lead.ready.fix.lookLabel", { defaultValue: "Pick a model that keeps a look" })}</option>
            {ready.lookModels.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
          </select>
        </label>
      );
    }
    return null;
  }

  return (
    <div className="lead-setup">
      <LeadBrief key={brief} brief={brief} suggestion={suggestedBrief(project.id)} busy={busy} onSave={onSaveBrief} />
      <section aria-labelledby="lead-size-title">
        <h4 id="lead-size-title" className="eyebrow">{t("lead.setup.size", { defaultValue: "Film size" })}</h4>
        <div className="preset-row" role="radiogroup" aria-labelledby="lead-size-title">
          {sizes.map((key) => {
            const level = ready?.resolutions[key]?.level;
            const fitWord = level === "safe"
              ? t("storyProjects.format.fit.safe", { defaultValue: "Fits" })
              : level === "tight"
                ? t("storyProjects.format.fit.tight", { defaultValue: "Tight" })
                : level === "wontfit"
                  ? t("storyProjects.format.fit.wontfit", { defaultValue: "Will not fit" })
                  : null;
            const on = project.defaults.resolution === key;
            return (
              <button key={key} type="button" role="radio" aria-checked={on} disabled={busy}
                className={`preset-pill${on ? " active" : ""}`} data-fit={level ?? "unknown"}
                onClick={() => !on && onUseSize(key)}>
                <span className="preset-pill-label">{sizeName(key)}</span>
                {fitWord ? <span className="preset-pill-sub">{fitWord}</span> : null}
              </button>
            );
          })}
        </div>
        <p className="muted-text lead-setup__size-note">
          {t("lead.setup.sizeNote", { defaultValue: "Fits, Tight and Will not fit say what this computer can make with the film's clips model. Shape, frame rate and models are in Film setup." })}
        </p>
      </section>
      <section aria-labelledby="lead-ready-title">
        <h4 id="lead-ready-title" className="eyebrow">{t("lead.setup.before", { defaultValue: "Before we start" })}</h4>
        {ready === null ? <p className="muted-text" role="status">{t("lead.setup.checking", { defaultValue: "Checking the models…" })}</p> : null}
        <ul className="lead-ready" aria-live="polite">
          {rows.map((row) => (
            <li key={row.id} className={`lead-ready__row lead-ready__row--${row.level}`} data-level={row.level} data-row={row.id}>
              <Mark level={row.level} />
              <span className="lead-ready__text">
                <span className="sr-only">
                  {row.level === "stop"
                    ? t("lead.ready.level.stop", { defaultValue: "Needs fixing:" })
                    : row.level === "warn"
                      ? t("lead.ready.level.warn", { defaultValue: "Note:" })
                      : ""}
                </span>
                {text(row)}
              </span>
              <span className="lead-ready__fix">{fix(row)}</span>
            </li>
          ))}
        </ul>
      </section>
      <div className="lead-setup__actions">
        <button type="button" className="primary-button" disabled={!startable || busy} onClick={onStart}
          aria-describedby={startable ? undefined : "lead-start-why"}>
          {again
            ? t("lead.setup.again", { defaultValue: "Start the lead again" })
            : t("lead.setup.start", { defaultValue: "Start the lead" })}
        </button>
        <button type="button" className="lead-link" onClick={onByHand}>
          {t("lead.setup.byHand", { defaultValue: "Work by hand instead" })}
        </button>
        {startable ? null : (
          <p id="lead-start-why" className="muted-text lead-setup__why">
            {ready === null
              ? t("lead.setup.checkingFirst", { defaultValue: "Start is off while the models are checked." })
              : t("lead.setup.fixFirst", { defaultValue: "Start is off until the lines marked above are fixed." })}
          </p>
        )}
      </div>
    </div>
  );
}
