/**
 * A film's model that is not used: it is on the disk and waits for its engine, or is probably too large here and
 * Automatic leaves it out, or the film names one that is not on the disk (`waiting_model` in `mcp_bridge/models.py`).
 * The one place for what every film screen says about it and for the button that helps, and for the warning about a too
 * large model that was chosen for the film.
 */
import i18next from "i18next";
import { createContext, useContext, type ReactElement } from "react";
import { useTranslation } from "react-i18next";
import type { LeadReady } from "../../api/storyboardLead";
import { HAS_OWN_BANNER, SdcppHelp } from "../../components/EngineMissingNotice";
import { engineMissingBothText, engineMissingText, engineStatusText } from "../../components/studio/engineText";
import { useSdcppCheck, type SdcppCheck } from "../../hooks/useSdcppInstall";
import type { StoryboardEstimate } from "../../api/storyboard";
import type { EngineMissing, TooLarge, WaitingModel } from "../../types";
import { lipSyncGapText } from "./LipSyncGap";
import type { ProjectAppTab } from "./ProjectShell";
import type { UseCandidateJob } from "./flow/style/useCandidateJob";
import type { UseStoryboardResult } from "./useStoryboard";

/** Opens the film's settings on Overview, where its models are chosen (`ProjectShell`). */
export const OpenFilmSettings = createContext<(() => void) | null>(null);

const named = (name: string, reason: string): string =>
  i18next.t("studio:engineMissing.named", { name, reason, defaultValue: "{name}: {reason}" });

/** "LTX-2.5: This model runs on the LTX-2.3 MLX engine, which is not installed yet.", and its size when that is a second reason. */
export function waitingText(model: WaitingModel): string {
  if (model.absent) {
    return model.absent === "not-offered"
      ? i18next.t("studio:waitingModel.notOffered", { name: model.name, defaultValue: "This film uses {name}, which is no longer offered on this computer. Choose another model for the film, under Models on Overview." })
      : i18next.t("studio:waitingModel.notInstalled", { name: model.name, defaultValue: "This film uses {name}, which is not installed. Install it, or choose another model for the film, under Models on Overview." });
  }
  if (model.tooLarge?.overTotal) {
    return i18next.t("studio:waitingModel.overTotal", {
      name: model.name, need: model.tooLarge.needGb ?? "?",
      defaultValue: "{name} is downloaded, but it cannot run on this computer: it takes about {need} GB, more than all of its memory. Choose a smaller model.",
    });
  }
  // It only just fits: "it takes 20.8 GB, and a model can use 21.4 GB" would say that it does (SF-14).
  const { needGb, usableGb } = model.tooLarge ?? {};
  const tight = needGb && usableGb && needGb <= usableGb ? { need: needGb, usable: usableGb } : null;
  if (model.engineMissing) {
    const engine = engineMissingText(model.engineMissing);
    if (tight) return named(model.name, i18next.t("studio:waitingModel.tight.also", {
      engine, ...tight,
      defaultValue: "{engine} It would also only just fit: it takes about {need} GB of the {usable} GB a model can use on this computer, which leaves too little for the rest of the work, so Automatic would not take it.",
    }));
    return named(model.name, model.tooLarge
      ? i18next.t("studio:waitingModel.alsoTooLarge", {
          engine, need: model.tooLarge.needGb ?? "?", usable: model.tooLarge.usableGb ?? "?",
          defaultValue: "{engine} It is also probably too large for this computer: it takes about {need} GB, and a model can use about {usable} GB here, so Automatic would not take it.",
        })
      : engine);
  }
  if (tight) return i18next.t("studio:waitingModel.tight.alone", {
    name: model.name, ...tight,
    defaultValue: "{name} is downloaded, but it only just fits: it takes about {need} GB of the {usable} GB a model can use on this computer, which leaves too little for the rest of the work. Automatic leaves it out. You can still choose it for the film, under Models on Overview.",
  });
  return i18next.t("studio:waitingModel.tooLarge", {
    name: model.name, need: model.tooLarge?.needGb ?? "?", usable: model.tooLarge?.usableGb ?? "?",
    defaultValue: "{name} is downloaded, but it is probably too large for this computer: it takes about {need} GB, and a model can use about {usable} GB here. Automatic leaves it out. You can still choose it for the film, under Models on Overview.",
  });
}

/** No model of this kind is installed at all. */
export const noModelText = (kind: "image" | "video"): string => kind === "image"
  ? i18next.t("studio:waitingModel.noPictures", { defaultValue: "No picture model is installed. Get one under Images > Models." })
  : i18next.t("studio:waitingModel.noClips", { defaultValue: "No clip model is installed. Get one under Video > Models." });

/** The same for a picture and a clip model that wait for one program: said once where one sentence does, which one that is
 * also too large needs for itself. Null when they wait for different ones. */
export function waitingBothText(pictures: WaitingModel, clips: WaitingModel): string | null {
  if (!clips.engineMissing || pictures.engineMissing?.engine !== clips.engineMissing.engine) return null;
  const once = pictures.tooLarge || clips.tooLarge ? null : engineMissingBothText(pictures.name, clips.name, clips.engineMissing);
  return once ?? `${waitingText(pictures)} ${waitingText(clips)}`;
}

/** Whether the Install button itself can stand here: stable-diffusion.cpp's works on every screen. */
export const installsHere = (model: WaitingModel): model is WaitingModel & { engineMissing: EngineMissing } =>
  model.engineMissing?.engine === "sdcpp" && model.engineMissing.installable;

/** What became of the engine since the screen read its data (`useSdcppCheck`), or null: nothing. */
const sinceInstall = (model: WaitingModel | undefined, check: SdcppCheck): string | null =>
  check && model?.engineMissing ? engineMissingText(model.engineMissing, check) : null;

type OpenAppTab = (tab: ProjectAppTab, search?: string) => void;

/** stable-diffusion.cpp's Install button; for another engine the way to its button, in the model's Studio; or the way to
 * another model, where the engine cannot be installed. */
export function WaitingModelHelp({ model, kind, onOpenAppTab }: { model: WaitingModel; kind: "image" | "video"; onOpenAppTab?: OpenAppTab }) {
  const { t } = useTranslation("studio");
  if (installsHere(model)) return <div className="waiting-model__install"><SdcppHelp gap={model.engineMissing} /></div>;
  if (!onOpenAppTab) return null;
  const picture = kind === "image";
  const [tab, label, search]: [ProjectAppTab, string, string?] = model.engineMissing?.installable
    ? picture
      ? ["image-studio", t("waitingModel.imageStudio", { defaultValue: "Open Image Studio" }), model.id]
      : ["video-studio", t("waitingModel.videoStudio", { defaultValue: "Open Video Studio" }), model.id]
    : picture
      ? ["image-models", t("flow.rest.dialog.getPictures", { defaultValue: "Get a picture model" })]
      : ["video-models", t("flow.rest.dialog.getClips", { defaultValue: "Get a clip model" })];
  const button = <button type="button" className="secondary-button" onClick={() => onOpenAppTab(tab, search)}>{label}</button>;
  return model.absent === "not-offered" ? <ChooseOnOverview otherwise={button} /> : button;
}

/** A model that is no longer offered is changed on Overview, not got again. `otherwise`: what is shown outside a film. */
function ChooseOnOverview({ otherwise }: { otherwise: ReactElement }) {
  const { t } = useTranslation("studio");
  const open = useContext(OpenFilmSettings);
  return open ? <button type="button" className="secondary-button" onClick={open}>{t("flow.shots.toOverview", { defaultValue: "Go to Overview" })}</button> : otherwise;
}

/** What the model waits for, said at once, and after an install politely, with what helps beside it, which is not part of
 * what is said. ``pictures``: the film's picture model, when it waits for the same program as this clip model. */
export function WaitingModelLine({ model, kind, pictures, onOpenAppTab }: { model: WaitingModel; kind: "image" | "video"; pictures?: WaitingModel; onOpenAppTab?: OpenAppTab }) {
  const since = sinceInstall(model, useSdcppCheck(model.engineMissing, model.id));
  return (
    <>
      <span>
        <span role="alert">{since ? null : (pictures && waitingBothText(pictures, model)) ?? waitingText(model)}</span>
        <span role="status">{since}</span>
      </span>
      {pictures && !installsHere(model) ? <WaitingModelHelp model={pictures} kind="image" onOpenAppTab={onOpenAppTab} /> : null}
      <WaitingModelHelp model={model} kind={kind} onOpenAppTab={onOpenAppTab} />
    </>
  );
}

/** A refused start as the app says it: in its own language when it names a model that is on the disk and not used. */
export function refusalText(error: string, ready: LeadReady | null | undefined): string {
  const gap = ready?.lines.map((line) => line.lipSync).find(Boolean);
  if (gap && error.includes("lip-sync")) return lipSyncGapText(gap);  // `automatic.lip_sync_sentence`
  const model = ready?.lines.map((line) => line.waiting).find((entry) => entry && error.includes(entry.name));
  return model ? waitingText(model) : error;
}

/** The same in a few words, for a table: "mflux engine not installed". */
export function waitingStatus(model: WaitingModel, check: SdcppCheck = null): string {
  if (model.absent) {
    return model.absent === "not-offered"
      ? i18next.t("studio:waitingModel.notOfferedShort", { defaultValue: "No longer offered" })
      : i18next.t("studio:statusLine.notInstalled", { defaultValue: "Not installed" });
  }
  return model.engineMissing
    ? engineStatusText(model.engineMissing, check)
    : i18next.t("studio:advice.tooLarge", { defaultValue: "Probably too large here" });
}

/** The warning about a model that was chosen for the film although it is probably too large: the Studios' own, with the
 * model's name where nothing beside it gives it. */
export function tooLargeText({ needGb, usableGb }: TooLarge, name?: string | null): string {
  const text = i18next.t("studio:memoryCheck.modelTooLarge", {
    need: needGb ?? "?", free: usableGb ?? "?",
    defaultValue: "This model needs about {need} GB at its recommended size, and a model can use about {free} GB here. The run may fail or be very slow; a smaller model will work better.",
  });
  return name ? named(name, text) : text;
}

/** The Studios' "Run anyway" for one run with a model that is probably too large. */
function RunAnywayTick({ checked, onChange }: { checked: boolean; onChange: (yes: boolean) => void }) {
  const { t } = useTranslation("studio");
  return (
    <label className="check-row">
      <input type="checkbox" checked={checked} onChange={(event) => onChange(event.target.checked)} />
      {t("estimate.dangerAck", { defaultValue: "Run anyway. I accept that the backend may crash." })}
    </label>
  );
}

/** The same warning on the Style and Cast steps, whose pictures are made with the film's own model. */
export function CandidateModelNote({ job: { price, runAnyway } }: { job: Pick<UseCandidateJob, "price" | "runAnyway"> }) {
  if (!price?.tooLarge) return null;
  return (
    <div className="callout warning" role="note">
      <p>{tooLargeText(price.tooLarge, price.modelName)}</p>
      <RunAnywayTick checked={runAnyway.accepted} onChange={runAnyway.accept} />
    </div>
  );
}

/** On a step's own card: why its Make is off (`reason`; the button points at it by `id`), with the button that helps, or
 * that the chosen model is probably too large, with the Studios' "Run anyway": without it the check before each run can
 * still stop it. */
export function StepModelNote({ id, estimate, kind, reason, onOpenAppTab, runAnyway }: { id?: string; estimate: StoryboardEstimate | null | undefined; kind: "image" | "video"; reason: string | null; onOpenAppTab?: OpenAppTab; runAnyway?: UseStoryboardResult["runAnyway"] }) {
  const waiting = estimate?.waiting?.[kind];
  const large = estimate?.tooLarge?.[kind];
  const since = sinceInstall(waiting, useSdcppCheck(waiting?.engineMissing, waiting?.id));
  const text = since ?? reason ?? (large ? tooLargeText(large, kind === "image" ? estimate?.imageModel : estimate?.videoModel) : null);
  if (!text) return null;
  return (
    <div className="callout warning" role="note">
      <p id={id} role="status">{text}</p>
      {waiting ? <div><WaitingModelHelp model={waiting} kind={kind} onOpenAppTab={onOpenAppTab} /></div> : null}
      {runAnyway && !reason ? <RunAnywayTick checked={runAnyway.accepted(kind)} onChange={(yes) => runAnyway.accept(kind, yes)} /> : null}
    </div>
  );
}

/** The same where the time of the next pictures would stand (Style, Cast). ``brief``: another card on the step says it
 * in full, with the button. ``id``: what the Make button, which is off, points at. */
export function WaitingModelTime({ id, model, brief = false, onOpenAppTab }: { id?: string; model: WaitingModel; brief?: boolean; onOpenAppTab?: OpenAppTab }) {
  const check = useSdcppCheck(model.engineMissing, model.id);
  if (brief) return <span id={id}>{waitingStatus(model, check)}</span>;
  return (
    <>
      <span id={id} role="status">{sinceInstall(model, check) ?? waitingText(model)}</span>{" "}
      <WaitingModelHelp model={model} kind="image" onOpenAppTab={onOpenAppTab} />
    </>
  );
}

/** Under a film's model picker: the chosen model is probably too large or is not on the disk, or the chosen or Automatic
 * model waits for an engine whose Install button is in its Studio, or Automatic leaves the one on the disk out. The other
 * engines have a notice of their own there (`FilmModelAdvice`), which says all about the `chosen` model and leaves out one
 * that Automatic would not take. */
export function WaitingModelNote({ ready, line, chosen = false, onOpenAppTab }: { ready: LeadReady | null | undefined; line: "pictures" | "clips"; chosen?: boolean; onOpenAppTab?: OpenAppTab }) {
  const facts = ready?.lines.find((entry) => entry.id === line);
  if (facts?.tooLarge) return <p className="callout warning" role="status" data-testid={`too-large-${line}`}>{tooLargeText(facts.tooLarge)}</p>;
  const model = facts?.waiting;
  if (!model || (model.engineMissing && (chosen || !model.tooLarge) && !HAS_OWN_BANNER.has(model.engineMissing.engine))) return null;
  return (
    <div className="callout warning" role="status" data-testid={`waiting-${line}`}>
      <p>{waitingText(model)}</p>
      {/* Another model is chosen right here in the picker above, and the row has its own way to get one. */}
      {model.absent ? null : <div><WaitingModelHelp model={model} kind={line === "pictures" ? "image" : "video"} onOpenAppTab={onOpenAppTab} /></div>}
    </div>
  );
}
