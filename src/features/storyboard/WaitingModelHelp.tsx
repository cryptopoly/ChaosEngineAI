/**
 * A film's model that is on the disk but is not used: it waits for its engine, or it is probably too large here and
 * Automatic leaves it out (`waiting_model` in `mcp_bridge/models.py`). The one place for what every film screen says
 * about it and for the button that helps, and for the warning about a too large model that was chosen for the film.
 */
import i18next from "i18next";
import { useTranslation } from "react-i18next";
import type { LeadReady } from "../../api/storyboardLead";
import { HAS_OWN_BANNER, SdcppHelp } from "../../components/EngineMissingNotice";
import { engineMissingBothText, engineMissingText, engineStatusText } from "../../components/studio/engineText";
import { useSdcppCheck, type SdcppCheck } from "../../hooks/useSdcppInstall";
import type { StoryboardEstimate } from "../../api/storyboard";
import type { EngineMissing, TooLarge, WaitingModel } from "../../types";
import type { ProjectAppTab } from "./ProjectShell";

const named = (name: string, reason: string): string =>
  i18next.t("studio:engineMissing.named", { name, reason, defaultValue: "{name}: {reason}" });

/** "LTX-2.5: This model runs on the LTX-2.3 MLX engine, which is not installed yet." */
export function waitingText(model: WaitingModel): string {
  if (model.engineMissing) return named(model.name, engineMissingText(model.engineMissing));
  return i18next.t("studio:waitingModel.tooLarge", {
    name: model.name, need: model.tooLarge?.needGb ?? "?", usable: model.tooLarge?.usableGb ?? "?",
    defaultValue: "{name} is downloaded, but it is probably too large for this computer: it takes about {need} GB, and a model can use about {usable} GB here. Automatic leaves it out. You can still choose it for the film, under Models on Overview.",
  });
}

/** The same for a picture and a clip model that wait for one program: said once where one sentence does. Null when they
 * wait for different ones. */
export function waitingBothText(pictures: WaitingModel, clips: WaitingModel): string | null {
  if (!clips.engineMissing || pictures.engineMissing?.engine !== clips.engineMissing.engine) return null;
  return engineMissingBothText(pictures.name, clips.name, clips.engineMissing) ?? `${waitingText(pictures)} ${waitingText(clips)}`;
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
  return <button type="button" className="secondary-button" onClick={() => onOpenAppTab(tab, search)}>{label}</button>;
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
  const model = ready?.lines.map((line) => line.waiting).find((entry) => entry && error.includes(entry.name));
  return model ? waitingText(model) : error;
}

/** The same in a few words, for a table: "mflux engine not installed". */
export function waitingStatus(model: WaitingModel, check: SdcppCheck = null): string {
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

/** On a step's own card: why its Make is off (`reason`), with the button that helps, or that the chosen model is probably
 * too large. */
export function StepModelNote({ estimate, kind, reason, onOpenAppTab }: { estimate: StoryboardEstimate | null | undefined; kind: "image" | "video"; reason: string | null; onOpenAppTab?: OpenAppTab }) {
  const waiting = estimate?.waiting?.[kind];
  const large = estimate?.tooLarge?.[kind];
  const since = sinceInstall(waiting, useSdcppCheck(waiting?.engineMissing, waiting?.id));
  const text = since ?? reason ?? (large ? tooLargeText(large, kind === "image" ? estimate?.imageModel : estimate?.videoModel) : null);
  if (!text) return null;
  return (
    <div className="callout warning" role="note">
      <p role="status">{text}</p>
      {waiting ? <div><WaitingModelHelp model={waiting} kind={kind} onOpenAppTab={onOpenAppTab} /></div> : null}
    </div>
  );
}

/** The same where the time of the next pictures would stand (Style, Cast). ``brief``: another card on the step says it
 * in full, with the button. */
export function WaitingModelTime({ model, brief = false, onOpenAppTab }: { model: WaitingModel; brief?: boolean; onOpenAppTab?: OpenAppTab }) {
  const check = useSdcppCheck(model.engineMissing, model.id);
  if (brief) return <>{waitingStatus(model, check)}</>;
  return (
    <>
      <span role="status">{sinceInstall(model, check) ?? waitingText(model)}</span>{" "}
      <WaitingModelHelp model={model} kind="image" onOpenAppTab={onOpenAppTab} />
    </>
  );
}

/** Under a film's model picker: the chosen model is probably too large, or the chosen or Automatic model waits for an
 * engine whose Install button is in its Studio (the other engines have a notice of their own there,
 * `EngineMissingNotice`), or Automatic leaves the one on the disk out. */
export function WaitingModelNote({ ready, line, onOpenAppTab }: { ready: LeadReady | null | undefined; line: "pictures" | "clips"; onOpenAppTab?: OpenAppTab }) {
  const facts = ready?.lines.find((entry) => entry.id === line);
  if (facts?.tooLarge) return <p className="callout warning" role="status" data-testid={`too-large-${line}`}>{tooLargeText(facts.tooLarge)}</p>;
  const model = facts?.waiting;
  if (!model || (model.engineMissing && !HAS_OWN_BANNER.has(model.engineMissing.engine))) return null;
  return (
    <div className="callout warning" role="status" data-testid={`waiting-${line}`}>
      <p>{waitingText(model)}</p>
      <div><WaitingModelHelp model={model} kind={line === "pictures" ? "image" : "video"} onOpenAppTab={onOpenAppTab} /></div>
    </div>
  );
}
