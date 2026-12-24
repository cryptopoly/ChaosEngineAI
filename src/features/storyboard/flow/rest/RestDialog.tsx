/**
 * The confirm dialog of "Do the rest for me" (design review B1): before anything runs, the steps left with what each
 * makes and its time (from the estimate routes: the candidates', the batch's and the music's), the models, the total,
 * how long renders are approved for, and Start and Cancel. A model a step left needs that is not installed (or a
 * writer not loaded) is said with its fix, and Start stays off.
 */
import { useEffect, useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { estimateStoryboardBatch } from "../../../../api";
import type { LeadReady, RestPlan, RestStepId } from "../../../../api/storyboardLead";
import { useDialogFocus } from "../../../../hooks/useDialogFocus";
import { useSdcppChanges } from "../../../../hooks/useSdcppInstall";
import type { StoryboardProject } from "../../../../types";
import { LipSyncGapHelp, lipSyncGapText } from "../../LipSyncGap";
import type { PlanChatDeps } from "../../planChatDeps";
import type { ProjectAppTab } from "../../ProjectShell";
import {
  estimatePlanned, filmMusicSeconds, GUESSED_CAST, PLANNED_SHOT_SECONDS, plannedShots, priceMusic, usePlannedShots, type PlannedShots,
} from "../overview/filmPrice";
import { priceCandidates } from "../style/candidatesApi";
import { formatSeconds } from "../style/flowRefsLogic";
import { linesSecondsPer, restNeeds, restProblems, restRows, restVoiceNames, type RestProblem, type RestRow } from "./restLogic";
import { getAmbience } from "../../sound/soundApi";
import { tooLargeText, waitingBothText, WaitingModelLine } from "../../WaitingModelHelp";
import { useVoiceList } from "../../useVoiceList";
import { getLinesState } from "../../voices/voicesApi";

/** A step's time: seconds, measured or estimated; null when not known (the writer's own time is never priced). */
export interface RestTime {
  seconds: number;
  measured: boolean;
}

export interface RestDialogProps {
  project: StoryboardProject;
  rest: RestPlan | null | undefined;
  stepNames: Record<RestStepId, string>;
  ready: LeadReady | null;
  chat: PlanChatDeps;
  /** Hours the run's renders are approved for. */
  hours: number;
  busy?: boolean;
  onOpenAppTab?: (tab: ProjectAppTab, search?: string) => void;
  onStart: () => void;
  onCancel: () => void;
  /** The estimate routes (tests). */
  price?: typeof priceRow;
}

const quiet = <T,>(promise: Promise<T>) => promise.catch(() => null);

/** Seconds one spoken line takes to make before any was timed here (a short line with a local voice model). */
export const LINE_SECONDS = 3;
/**
 * A row's time from the existing estimate routes; null when it has none (the writer's own time) or a route has no
 * figure. Every step that renders is priced, also before its shots or references exist: pictures with their
 * reference pictures, clips at their size, the music as Overview prices it (`filmPrice.ts`). `planned`: the shots the
 * film will have while none is written.
 */
export async function priceRow(row: RestRow, project: StoryboardProject, planned: PlannedShots | null = plannedShots(project)): Promise<RestTime | null> {
  const work = row.work;
  const add = (parts: Array<{ seconds: number | null | undefined; measured: boolean } | null>) => {
    const known = parts.filter((p): p is { seconds: number; measured: boolean } => Boolean(p && p.seconds && p.seconds > 0));
    return known.length ? { seconds: known.reduce((sum, p) => sum + p.seconds, 0), measured: known.every((p) => p.measured) } : null;
  };
  const timed = async (estimate: ReturnType<typeof estimateStoryboardBatch>) => {
    const got = await quiet(estimate);
    return got ? { seconds: got.seconds, measured: got.basis === "measured" } : null;
  };
  const batch = (body: Parameters<typeof estimateStoryboardBatch>[1]) => timed(estimateStoryboardBatch(project.id, body));
  if (work.kind === "make") {
    const prices = await Promise.all(work.refIds.map((refId) => quiet(priceCandidates(project.id, refId, 1))));
    return add(prices.map((p) => (p?.estimate ? { seconds: p.estimate.seconds, measured: p.estimate.basis === "measured" } : null)));
  }
  if (work.kind === "describeStyle") {
    return add([await batch({ what: "still", planned: { shots: 1, seconds: PLANNED_SHOT_SECONDS, refs: 0 } })]);
  }
  if (work.kind === "writeCast") {
    const refs = project.flow?.styleSkipped ? 0 : 1;
    return add([await batch({ what: "still", planned: { shots: GUESSED_CAST, seconds: PLANNED_SHOT_SECONDS, refs } })]);
  }
  if (work.kind === "pictures") {
    if (work.shotIds?.length) return add([await batch({ what: "still", shotIds: work.shotIds, draft: false, referencesMade: true })]);
    return work.shotIds === null && planned ? add([await timed(estimatePlanned(project.id, planned, "still", false))]) : null;
  }
  if (work.kind === "clips") {
    if (work.draftIds === null) {
      return planned ? add([await timed(estimatePlanned(project.id, planned, "clip", true))]) : null;
    }
    const [draft, full] = await Promise.all([
      work.draftIds.length ? batch({ what: "clip", shotIds: work.draftIds, draft: true }) : null,
      work.fullIds?.length ? batch({ what: "clip", shotIds: work.fullIds, draft: false }) : null,
    ]);
    return add([draft, full]);
  }
  if (work.kind === "lines" && !work.speech) {
    // Timed from this session's speech jobs for the film when there are some, else a few seconds a line.
    const state = await quiet(getLinesState(project.id));
    const per = state ? linesSecondsPer(state.jobs) : null;
    return { seconds: work.n * (per ?? LINE_SECONDS), measured: per !== null };
  }
  if (work.kind === "ambience" && work.from === "model") {
    const got = await quiet(getAmbience(project.id));
    return add([got?.estimate ? { seconds: got.estimate.seconds, measured: got.estimate.basis === "measured" } : null]);
  }
  if (work.kind === "music" && work.seconds !== null && project.defaults.musicModel !== "none") {
    return priceMusic(project.id, project.defaults.musicModel, work.seconds);
  }
  return null;
}

/** A row that takes a moment (a pick, ambience cut from clip sound) or does nothing (lines no voice can speak). */
function takesNoTime(work: RestRow["work"]): boolean {
  return work.kind === "pick" || (work.kind === "ambience" && work.from === "clips") || (work.kind === "lines" && Boolean(work.speech));
}

/**
 * The dialog's total: every priced step summed, whether the writer's own time (never priced) comes on top, and the
 * steps whose time is not known, so the total is only the least it takes (ST-12). Null while nothing is priced.
 */
export function restTotal(rows: readonly RestRow[], times: ReadonlyArray<RestTime | null>): { seconds: number; writing: boolean; unknown: RestRow[] } | null {
  const known = times.filter((time): time is RestTime => time !== null);
  if (!known.length) return null;
  const writes = (row: RestRow) => row.work.kind === "describeStyle" || row.work.kind === "writeCast" || row.work.kind === "writeShots";
  return {
    seconds: known.reduce((sum, time) => sum + time.seconds, 0),
    writing: rows.some(writes),
    unknown: rows.filter((row, i) => times[i] == null && row.work.kind !== "writeShots" && !takesNoTime(row.work)),
  };
}

/**
 * The rows' times, null while they are worked out. They stay with the rows they were worked out for: when the steps
 * left arrive or change, the new rows wait for their own (ST-21).
 */
export function useRestTimes(
  rows: readonly RestRow[], project: StoryboardProject, planned: PlannedShots | null, loading: boolean, price: typeof priceRow = priceRow,
): Array<RestTime | null> | null {
  const key = rows.map((row) => `${row.step}.${row.work.kind}`).join(",");
  const [priced, setPriced] = useState<{ key: string; times: Array<RestTime | null> } | null>(null);
  const engineChanges = useSdcppChanges();
  const plan = JSON.stringify(planned);
  useEffect(() => {
    if (loading) return;
    let live = true;
    void Promise.all(rows.map((row) => price(row, project, planned).catch(() => null))).then((times) => {
      if (live) setPriced({ key, times });
    });
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- priced once a project revision, when the planned shots change and when an engine came
  }, [project.id, project.revision, plan, key, loading, engineChanges]);
  return priced?.key === key ? priced.times : null;
}

export function RestDialog({ project, rest, stepNames, ready, chat, hours, busy = false, onOpenAppTab, onStart, onCancel, price = priceRow }: RestDialogProps) {
  const { t } = useTranslation("studio");
  const dialog = useRef<HTMLDivElement>(null);
  useDialogFocus(dialog, { onEscape: onCancel });
  // A button that goes away while it has the keyboard (Install, once it is done) hands it on: to Start, or to the heading
  // until Start is possible.
  const heading = useRef<HTMLHeadingElement>(null);
  const start = useRef<HTMLButtonElement>(null);
  const focused = useRef<Element | null>(null);
  useEffect(() => {
    const has = document.activeElement;
    const gone = focused.current !== null && !focused.current.isConnected && (has === null || has === document.body);
    if (gone || (has !== null && has === heading.current)) (start.current && !start.current.disabled ? start : heading).current?.focus();
  });
  const { planned, loading } = usePlannedShots(project);
  const musicSeconds = filmMusicSeconds(project, planned);
  const rows = useMemo(() => restRows(rest, project, musicSeconds), [rest, project, musicSeconds]);
  const inClip = rest?.steps.find((step) => step.id === "timeline")?.inClip ?? 0;
  const times = useRestTimes(rows, project, planned, loading, price);

  const chatModels = chat.chatModels ?? [];
  const writerKey = project.defaults.chatModel ?? chat.preferredChatModel ?? null;
  const writerChoice = chatModels.find((m) => m.key === writerKey) ?? chatModels[0] ?? null;
  const problems = restProblems(rows, {
    chatLoaded: Boolean(chat.loadedChatModel), chatInstalled: chatModels.length, preferredChat: writerChoice?.label ?? null, ready,
  });
  // Pictures and clips can wait for the same program: the line for the clips then says it for both.
  const waits = problems.filter((p) => p.kind === "waiting");
  const sharing = waits.length === 2 && waitingBothText(waits[0].model, waits[1].model) ? waits[0] : null;
  const needs = restNeeds(rows);
  // Chosen for the film although it is probably too large here: used, with the Studios' warning.
  const tooLarge = (ready?.lines ?? []).filter((entry) => entry.tooLarge && entry.id !== "music" && needs[entry.id]);
  const line = (id: "pictures" | "clips" | "music") => ready?.lines.find((l) => l.id === id)?.model ?? null;
  const none = t("flow.rest.dialog.none", { defaultValue: "none" });
  // The voices and the sound model, when the steps left speak lines or make ambience (polish review M8).
  const linesRow = rows.find((row) => row.work.kind === "lines")?.work;
  const ambienceRow = rows.find((row) => row.work.kind === "ambience" && row.work.from === "model");
  const { voices } = useVoiceList(Boolean(linesRow));
  const [soundModel, setSoundModel] = useState<string | null>(null);
  useEffect(() => {
    if (!ambienceRow) return;
    let live = true;
    void quiet(getAmbience(project.id)).then((state) => live && setSoundModel(state?.model ? state.model.name ?? state.model.id : null));
    return () => {
      live = false;
    };
  }, [project.id, Boolean(ambienceRow)]); // eslint-disable-line react-hooks/exhaustive-deps -- read once a dialog
  const voiceNames = restVoiceNames(project, voices);
  const models = [
    [t("flow.rest.dialog.writer", { defaultValue: "Writer" }), chat.loadedChatModel ?? none],
    [t("flow.rest.dialog.picturesModel", { defaultValue: "Pictures" }), line("pictures") ?? none],
    [t("flow.rest.dialog.clipsModel", { defaultValue: "Clips" }), line("clips") ?? none],
    [t("flow.rest.dialog.musicModel", { defaultValue: "Music" }), project.defaults.musicModel === "none" ? none : line("music") ?? none],
    ...(linesRow && linesRow.kind === "lines" ? [[
      t("flow.rest.dialog.voiceModel", { defaultValue: "Voices" }),
      linesRow.speech ? none : voiceNames.length ? voiceNames.join(", ") : t("flow.rest.dialog.voicesPicked", { defaultValue: "picked when the lines are spoken" }),
    ]] : []),
    ...(ambienceRow ? [[t("flow.rest.dialog.soundModel", { defaultValue: "Sound" }), soundModel ?? none]] : []),
  ];
  const total = times === null ? null : restTotal(rows, times);

  function what(row: RestRow): string {
    const work = row.work;
    switch (work.kind) {
      case "pick": return t("flow.rest.dialog.pick", { defaultValue: "{n, plural, one {picks the first picture made} other {picks the first picture of each of #}}", n: work.n });
      case "make": return t("flow.rest.dialog.make", { defaultValue: "{n, plural, one {makes 1 picture and picks it} other {makes 1 picture of each of # and picks it}}", n: work.n });
      case "describeStyle": return t("flow.rest.dialog.describeStyle", { defaultValue: "the writer describes the look, then 1 picture is made and picked" });
      case "writeCast": return t("flow.rest.dialog.writeCast", { defaultValue: "the writer suggests the cast from the brief, then 1 picture of each is made and picked" });
      case "writeShots": return work.shots
        ? t("flow.rest.dialog.finishShots", { defaultValue: "the writer finishes the shots" })
        : work.filmSeconds
          ? t("flow.rest.dialog.writeShots", { defaultValue: "the writer writes the shots to fill {time}", time: formatSeconds(work.filmSeconds) })
          : t("flow.rest.dialog.writeShotsPlain", { defaultValue: "the writer writes the shots" });
      case "pictures": return work.shotIds === null
        ? t("flow.rest.dialog.picturesEach", { defaultValue: "1 picture for each shot" })
        : t("flow.rest.dialog.picturesWork", { defaultValue: "{n, plural, one {# picture} other {# pictures}}, one a shot", n: work.shotIds.length });
      case "clips": return work.draftIds === null
        ? t("flow.rest.dialog.clipsEach", { defaultValue: "1 clip for each shot, at its clip size" })
        : t("flow.rest.dialog.clipsWork", {
          defaultValue: "{n, plural, one {# clip} other {# clips}} ({draft} draft size, {full} full size)",
          n: (work.draftIds?.length ?? 0) + (work.fullIds?.length ?? 0), draft: work.draftIds?.length ?? 0, full: work.fullIds?.length ?? 0,
        });
      case "music": return work.seconds === null
        ? t("flow.rest.dialog.musicWorkPlain", { defaultValue: "makes the music and places it" })
        : t("flow.rest.dialog.musicWork", { defaultValue: "makes {time} of music and places it", time: formatSeconds(work.seconds) });
      case "lines": return work.speech
        ? t("flow.rest.dialog.linesSilent", { defaultValue: "{n, plural, one {# spoken line stays silent} other {# spoken lines stay silent}}: no voice is ready", n: work.n })
        : t("flow.rest.dialog.linesWork", { defaultValue: "{n, plural, one {speaks # line} other {speaks # lines}}, each in its speaker's voice", n: work.n });
      case "ambience": return work.from === "clips"
        ? t("flow.rest.dialog.ambienceClips", { defaultValue: "{n, plural, one {cuts # ambience bed} other {cuts # ambience beds}} from the scenes' own clip sound", n: work.n })
        : t("flow.rest.dialog.ambienceWork", { defaultValue: "{n, plural, one {makes # ambience bed} other {makes # ambience beds}}, one a scene", n: work.n });
    }
  }

  function timeOf(i: number): string {
    if (times === null) return t("flow.rest.dialog.pricing", { defaultValue: "working it out…" });
    const time = times[i];
    const work = rows[i].work;
    // A row that does nothing (lines no voice can speak) has no time (polish review M8).
    if (work.kind === "lines" && work.speech) return "";
    if (!time) return takesNoTime(work) ? t("flow.rest.dialog.instant", { defaultValue: "a moment" }) : t("flow.rest.dialog.unknown", { defaultValue: "time not known" });
    return time.measured
      ? t("flow.rest.dialog.measured", { defaultValue: "about {time}, measured", time: formatSeconds(time.seconds) })
      : t("flow.rest.dialog.estimated", { defaultValue: "about {time}, estimated", time: formatSeconds(time.seconds) });
  }

  // The words alone are an alert: an Install button's progress, read out with every figure, would drown them.
  const say = (words: string) => <span role="alert">{words}</span>;

  /** What a row makes, in a word, for the steps the total leaves out. */
  function partName(row: RestRow): string {
    switch (row.work.kind) {
      case "music": return t("flow.rest.dialog.musicModel", { defaultValue: "Music" });
      case "lines": return t("flow.rest.dialog.voiceModel", { defaultValue: "Voices" });
      case "ambience": return t("flow.rest.dialog.soundModel", { defaultValue: "Sound" });
      default: return stepNames[row.step];
    }
  }

  function totalText(): string {
    if (!total) return t("flow.rest.dialog.unknown", { defaultValue: "time not known" });
    const time = formatSeconds(total.seconds);
    if (total.unknown.length) {
      return total.writing
        ? t("flow.rest.dialog.totalAtLeastPlus", { defaultValue: "at least {time}, plus the writing", time })
        : t("flow.rest.dialog.totalAtLeast", { defaultValue: "at least {time}", time });
    }
    return total.writing
      ? t("flow.rest.dialog.totalPlus", { defaultValue: "about {time}, plus the writing", time })
      : t("flow.rest.dialog.totalAbout", { defaultValue: "about {time}", time });
  }

  function problem(p: RestProblem) {
    const get = (tab: ProjectAppTab, label: string) => onOpenAppTab ? (
      <button type="button" className="secondary-button" onClick={() => onOpenAppTab(tab)}>{label}</button>
    ) : null;
    switch (p.kind) {
      case "noWriter":
        return <>{say(t("flow.rest.dialog.noWriter", { defaultValue: "No chat model is installed. The writer needs one." }))} {get("chat-models", t("flow.rest.dialog.getWriter", { defaultValue: "Get a chat model" }))}</>;
      case "writerNotLoaded":
        return (
          <>
            {say(t("flow.rest.dialog.writerNotLoaded", { defaultValue: "The writer is not loaded." }))}{" "}
            {writerChoice && chat.onLoadChatModel ? (
              <button type="button" className="secondary-button" onClick={() => void chat.onLoadChatModel?.(writerChoice.key)}>
                {t("flow.rest.dialog.load", { defaultValue: "Load {model}", model: writerChoice.label })}
              </button>
            ) : null}
          </>
        );
      case "noPictures":
        return <>{say(t("flow.rest.dialog.noPictures", { defaultValue: "No picture model is installed." }))} {get("image-models", t("flow.rest.dialog.getPictures", { defaultValue: "Get a picture model" }))}</>;
      case "noClips":
        return <>{say(t("flow.rest.dialog.noClips", { defaultValue: "No clip model is installed." }))} {get("video-models", t("flow.rest.dialog.getClips", { defaultValue: "Get a clip model" }))}</>;
      case "waiting":
        return <WaitingModelLine model={p.model} kind={p.media} pictures={p.media === "video" ? sharing?.model : undefined} onOpenAppTab={onOpenAppTab} />;
      case "lipSync":
        return <>{say(lipSyncGapText(p.gap))} <LipSyncGapHelp /></>;
    }
  }

  const title = t("flow.doTheRest", { defaultValue: "Do the rest for me" });
  return (
    <div className="modal-overlay" onMouseDown={(event) => event.target === event.currentTarget && onCancel()}>
      <div ref={dialog} className="modal-content flow-rest-dialog" role="dialog" aria-modal="true" aria-labelledby="flow-rest-dialog-title" data-testid="rest-dialog"
        onFocus={(event) => { focused.current = event.target; }} onBlur={() => { focused.current = null; }}>
        <div className="modal-header">
          <h3 id="flow-rest-dialog-title" ref={heading} tabIndex={-1}>{title}</h3>
        </div>
        <div className="modal-body">
          {rows.length === 0 ? (
            <p>{rest
              ? t("flow.rest.nothingLeft", { defaultValue: "Every step before Export is done." })
              : t("flow.rest.dialog.reading", { defaultValue: "Reading what is left to do…" })}</p>
          ) : (
            <>
              <p>{t("flow.rest.dialog.intro", { defaultValue: "These steps are not done yet. They run in order, with the models below:" })}</p>
              <ul className="flow-rest-dialog__steps">
                {rows.map((row, i) => (
                  <li key={`${row.step}-${row.work.kind}`} data-step={row.step} data-work={row.work.kind}>
                    <span><strong>{stepNames[row.step]}</strong>: {what(row)}</span>
                    <span className="muted-text">{timeOf(i)}</span>
                  </li>
                ))}
              </ul>
              {inClip > 0 ? (
                <p className="muted-text" data-testid="rest-in-clip">
                  {t("flow.rest.dialog.inClip", { defaultValue: "{n, plural, one {# line is said} other {# lines are said}} in the clips by the people in the picture, in their own voices; only the Narrator's lines and lines said off screen are spoken by a voice.", n: inClip })}
                </p>
              ) : null}
              <dl className="flow-rest-dialog__models">
                {models.map(([label, name]) => (
                  <div key={label}><dt>{label}</dt><dd>{name}</dd></div>
                ))}
              </dl>
              <p className="flow-rest-dialog__total">
                <strong>{t("flow.rest.dialog.total", { defaultValue: "All of it" })}</strong>{" "}
                {times === null ? t("flow.rest.dialog.pricing", { defaultValue: "working it out…" }) : totalText()}
              </p>
              {total?.unknown.length ? (
                <p className="muted-text" data-testid="rest-not-counted">
                  {t("flow.rest.dialog.notCounted", { defaultValue: "Not counted, as the time is not known: {steps}.", steps: total.unknown.map(partName).join(", ") })}
                </p>
              ) : null}
              <p className="muted-text">
                {t("flow.rest.dialog.grant", {
                  defaultValue: "{hours, plural, one {Renders are approved for up to # hour.} other {Renders are approved for up to # hours.}} It takes the first picture of each and marks it Writer's pick, and stops before Export. You can stop it at any time.",
                  hours,
                })}
              </p>
              {tooLarge.map((entry) => (
                <p key={entry.id} className="callout warning" role="note">{tooLargeText(entry.tooLarge!, entry.model)}</p>
              ))}
              {problems.length ? (
                <ul className="flow-rest-dialog__problems">
                  {problems.filter((p) => p !== sharing).map((p) => <li key={p.kind === "waiting" ? p.media : p.kind}>{problem(p)}</li>)}
                </ul>
              ) : null}
            </>
          )}
        </div>
        <div className="modal-footer">
          <button type="button" className="secondary-button" onClick={onCancel} data-autofocus={problems.length || !rows.length ? "" : undefined}>
            {t("storyboard.cancel", { defaultValue: "Cancel" })}
          </button>
          {rows.length ? (
            <button ref={start} type="button" className="primary-button" disabled={busy || problems.length > 0} onClick={onStart}
              data-autofocus={problems.length ? undefined : ""}>
              {t("flow.rest.dialog.start", { defaultValue: "Start" })}
            </button>
          ) : null}
        </div>
      </div>
    </div>
  );
}
