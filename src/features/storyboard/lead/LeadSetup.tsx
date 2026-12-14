/**
 * Film setup's left side (D0230): the brief and the "Before we start" list. Each line is fine, a warning or a
 * stop; a stop keeps Start off and offers its fix on the line. Start is the main button; "Work by hand instead"
 * leaves the lead idle.
 */
import { useState } from "react";
import { useTranslation } from "react-i18next";
import type { LeadGrant, LeadReady } from "../../../api/storyboardLead";
import { formatGb } from "../../../components/RunEstimateStrip";
import { adviceLicenceText } from "../../../components/studio/adviceText";
import type { StoryboardProject } from "../../../types";
import type { PlanChatDeps } from "../PlanTab";
import type { ProjectAppTab } from "../ProjectShell";
import { suggestedBrief } from "./briefSuggestion";
import { LeadBrief } from "./LeadBrief";
import { FilmSize, sizeName } from "./FilmSize";
import { canStart, readyRows, type ReadyRow } from "./leadReady";
import { LeadWorkChoice } from "./LeadWork";

export interface LeadSetupProps {
  project: StoryboardProject;
  ready: LeadReady | null;
  chat: PlanChatDeps;
  busy: boolean;
  /** The lead ran before (a stopped thread exists): the button reads Carry on. */
  again: boolean;
  /** How the lead works, chosen before every new run: Start waits for it. */
  work: LeadGrant | null;
  hours: number;
  onWork: (mode: LeadGrant) => void;
  onHours: (hours: number) => void;
  onStart: () => void;
  onByHand: () => void;
  onOpenAppTab?: (tab: ProjectAppTab, search?: string) => void;
  onUseSize: (resolution: string) => void;
  onUseImageModel: (id: string) => void;
  onUseVideoModel: (id: string) => void;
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

export function LeadSetup({ project, ready, chat, busy, again, work, hours, onWork, onHours, onStart, onByHand, onOpenAppTab, onUseSize, onUseImageModel, onUseVideoModel, onSaveBrief }: LeadSetupProps) {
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
  const preferred = chat.chatModels?.find((m) => m.key === chat.preferredChatModel) ?? chat.chatModels?.[0];

  // The chat model recommended to lead a film, and its installed copy when there is one.
  const leadPick = ready?.leadRecommended ?? null;
  const leadCopy = leadPick?.installed
    ? chat.chatModels?.find((m) => m.repo && (m.repo === leadPick.id || leadPick.id.startsWith(`${m.repo}-`) || leadPick.id.startsWith(`${m.repo}~`)))
    : undefined;

  async function load(key = preferred?.key) {
    if (!key || !chat.onLoadChatModel) return;
    setLoading(true);
    try {
      await chat.onLoadChatModel(key);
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
        return t("lead.ready.contextShort", { defaultValue: "This chat model can keep only a short conversation in mind. A long film may need the lead to start afresh part way." });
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
        if (row.line?.wordsOnly) {
          return t("lead.ready.clips.words", { defaultValue: "Clips: {model} makes clips from words only, so a clip cannot start from its shot's picture.", model });
        }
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
        return t("lead.ready.music.missing", { defaultValue: "No music model is ready on this computer, so the film will have no music." });
      default:
        return t("lead.ready.rest", { defaultValue: "The lead rests while a render runs, so the render gets the memory." });
    }
  }

  /** The model to offer on a line: the catalogue's pick for its job, when the line's own model falls short of
   * it (no model, a pictures model that cannot keep a look, a clips model that works from words only). */
  function offered(row: ReadyRow) {
    if (row.id === "lead") return row.code === "none-installed" || row.code === "no-tools" ? leadPick : null;
    const pick = row.line?.recommended;
    if (!pick || pick.id === row.line?.modelId) return null;
    const short = row.code === "missing" || row.code === "not-installed"
      || (row.id === "pictures" && row.code === "words-only")
      || (row.id === "clips" && row.line?.wordsOnly === true && row.level !== "stop");
    return short ? pick : null;
  }

  const tf = t as unknown as (key: string, options: Record<string, unknown>) => string;

  function advice(row: ReadyRow) {
    const pick = offered(row);
    if (!pick) return null;
    const licence = adviceLicenceText(tf, pick);
    return (
      <span className="lead-ready__advice">
        {t("advice.recommendedIs", { model: pick.name, reason: pick.reason, defaultValue: "Recommended: {model}. {reason}" })}
        {licence ? ` ${licence}` : ""}
      </span>
    );
  }

  /** One button for the offered model: switch to it when it is installed, else open its Models page. */
  function offer(row: ReadyRow) {
    const pick = offered(row);
    if (!pick) return null;
    if (pick.installed) {
      if (row.id === "music") return null; // a film has no music model of its own to set
      return (
        <button type="button" className="secondary-button" disabled={busy}
          onClick={() => (row.id === "pictures" ? onUseImageModel : onUseVideoModel)(pick.id)}>
          {t("advice.switchTo", { model: pick.name, defaultValue: "Switch to {model}" })}
        </button>
      );
    }
    if (!onOpenAppTab) return null;
    const tab: ProjectAppTab = row.id === "pictures" ? "image-models" : row.id === "clips" ? "video-models" : "music-models";
    return (
      <button type="button" className="secondary-button" onClick={() => onOpenAppTab(tab)}>
        {pick.sizeGb
          ? t("advice.getSized", { model: pick.name, size: formatGb(tf, pick.sizeGb), defaultValue: "Get {model} ({size})" })
          : t("advice.get", { model: pick.name, defaultValue: "Get {model}" })}
      </button>
    );
  }

  function fix(row: ReadyRow) {
    const open = (tab: ProjectAppTab, label: string) => onOpenAppTab ? (
      <button type="button" className="secondary-button" onClick={() => onOpenAppTab(tab)}>{label}</button>
    ) : null;
    const anyway = row.id === "lead" && row.code === "no-tools" ? (
      <button type="button" className="lead-link" onClick={() => setToolsAnyway(true)}>
        {t("lead.ready.fix.anyway", { defaultValue: "Try it anyway" })}
      </button>
    ) : null;
    if (row.id === "lead" && leadPick && (row.code === "none-installed" || row.code === "no-tools")) {
      // One button for the recommended lead: load it when it is here, else open Chat Models on its row.
      const main = leadCopy && chat.onLoadChatModel ? (
        <button type="button" className="secondary-button" disabled={loading} onClick={() => void load(leadCopy.key)}>
          {loading
            ? t("lead.ready.fix.loading", { defaultValue: "Loading…" })
            : t("lead.ready.fix.load", { defaultValue: "Load {model}", model: leadPick.name })}
        </button>
      ) : onOpenAppTab ? (
        <button type="button" className="secondary-button" onClick={() => onOpenAppTab("chat-models", leadPick.name)}>
          {leadPick.installed
            ? t("lead.ready.fix.chatModels", { defaultValue: "Open Chat Models" })
            : leadPick.sizeGb
              ? t("advice.getSized", { model: leadPick.name, size: formatGb(tf, leadPick.sizeGb), defaultValue: "Get {model} ({size})" })
              : t("advice.get", { model: leadPick.name, defaultValue: "Get {model}" })}
        </button>
      ) : null;
      return <>{main}{anyway}</>;
    }
    const offering = offer(row);
    if (offering) return offering;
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
    if (anyway) return anyway;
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
    if (row.id === "music" && row.code === "missing") return open("music-models", t("lead.ready.fix.musicModels", { defaultValue: "Open Music Models" }));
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
      <FilmSize project={project} ready={ready} busy={busy} onUseSize={onUseSize} />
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
                {advice(row)}
              </span>
              <span className="lead-ready__fix">{fix(row)}</span>
            </li>
          ))}
        </ul>
      </section>
      {/* One thing at a time: how the lead works is asked once nothing above keeps Start off. */}
      {startable ? (
        <LeadWorkChoice value={work} hours={hours} suggested={ready?.stepsAside === true} busy={busy} onChange={onWork} onHours={onHours} />
      ) : null}
      <div className="lead-setup__actions">
        <button type="button" className="primary-button" disabled={!startable || work === null || busy} onClick={onStart}
          aria-describedby={startable && work !== null ? undefined : "lead-start-why"}>
          {again
            ? t("lead.setup.again", { defaultValue: "Start the lead again" })
            : t("lead.setup.start", { defaultValue: "Start the lead" })}
        </button>
        <button type="button" className="lead-link" onClick={onByHand}>
          {t("lead.setup.byHand", { defaultValue: "Work by hand instead" })}
        </button>
        {startable && work !== null ? null : (
          <p id="lead-start-why" className="muted-text lead-setup__why">
            {ready === null
              ? t("lead.setup.checkingFirst", { defaultValue: "Start is off while the models are checked." })
              : !startable
                ? t("lead.setup.fixFirst", { defaultValue: "Start is off until the lines marked above are fixed." })
                : t("lead.work.chooseFirst", { defaultValue: "Choose how the lead should work." })}
          </p>
        )}
      </div>
    </div>
  );
}
