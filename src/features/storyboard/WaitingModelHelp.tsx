/**
 * A film's model that is on the disk but waits for its engine (`waiting_model` in `mcp_bridge/models.py`): the one place
 * for what every film screen says about it, and for the button that helps.
 */
import i18next from "i18next";
import { useTranslation } from "react-i18next";
import type { LeadReady } from "../../api/storyboardLead";
import { HAS_OWN_BANNER, SdcppHelp } from "../../components/EngineMissingNotice";
import { engineMissingText } from "../../components/studio/engineText";
import { useSdcppCheck } from "../../hooks/useSdcppInstall";
import type { WaitingModel } from "../../types";
import type { ProjectAppTab } from "./ProjectShell";

const named = (name: string, reason: string): string =>
  i18next.t("studio:engineMissing.named", { name, reason, defaultValue: "{name}: {reason}" });

/** "LTX-2.5: This model runs on the LTX-2.3 MLX engine, which is not installed yet." */
export function waitingText(model: WaitingModel): string {
  return named(model.name, engineMissingText(model.engineMissing));
}

/** Whether the Install button itself can stand here: stable-diffusion.cpp's works on every screen. */
export const installsHere = ({ engineMissing }: WaitingModel) => engineMissing.engine === "sdcpp" && engineMissing.installable;

type OpenAppTab = (tab: ProjectAppTab, search?: string) => void;

/** stable-diffusion.cpp's Install button; for another engine the way to its button, in the model's Studio; or the way to
 * another model, where the engine cannot be installed. */
export function WaitingModelHelp({ model, kind, onOpenAppTab }: { model: WaitingModel; kind: "image" | "video"; onOpenAppTab?: OpenAppTab }) {
  const { t } = useTranslation("studio");
  if (installsHere(model)) return <div className="waiting-model__install"><SdcppHelp gap={model.engineMissing} /></div>;
  if (!onOpenAppTab) return null;
  const picture = kind === "image";
  const [tab, label, search]: [ProjectAppTab, string, string?] = model.engineMissing.installable
    ? picture
      ? ["image-studio", t("waitingModel.imageStudio", { defaultValue: "Open Image Studio" }), model.id]
      : ["video-studio", t("waitingModel.videoStudio", { defaultValue: "Open Video Studio" }), model.id]
    : picture
      ? ["image-models", t("flow.rest.dialog.getPictures", { defaultValue: "Get a picture model" })]
      : ["video-models", t("flow.rest.dialog.getClips", { defaultValue: "Get a clip model" })];
  return <button type="button" className="secondary-button" onClick={() => onOpenAppTab(tab, search)}>{label}</button>;
}

/** What the model waits for, said at once, and after an install politely, with the button that helps below it, which is
 * not part of what is said; ``help`` false: the button stands below, for another model too. */
export function WaitingModelLine({ model, kind, help = true, onOpenAppTab }: { model: WaitingModel; kind: "image" | "video"; help?: boolean; onOpenAppTab?: OpenAppTab }) {
  const check = useSdcppCheck(model.engineMissing, model.id);
  return (
    <>
      <span>
        <span role="alert">{check ? null : waitingText(model)}</span>
        <span role="status">{check ? named(model.name, engineMissingText(model.engineMissing, check)) : null}</span>
      </span>
      {help ? <WaitingModelHelp model={model} kind={kind} onOpenAppTab={onOpenAppTab} /> : null}
    </>
  );
}

/** Under a film's model picker: the chosen or Automatic model waits for an engine whose Install button is in its Studio.
 * The other engines have a notice of their own there (`EngineMissingNotice`). */
export function WaitingModelNote({ ready, line, onOpenAppTab }: { ready: LeadReady | null | undefined; line: "pictures" | "clips"; onOpenAppTab?: OpenAppTab }) {
  const model = ready?.lines.find((entry) => entry.id === line)?.waiting;
  if (!model || !HAS_OWN_BANNER.has(model.engineMissing.engine)) return null;
  return (
    <div className="callout warning" role="status" data-testid={`waiting-${line}`}>
      <p>{waitingText(model)}</p>
      <WaitingModelHelp model={model} kind={line === "pictures" ? "image" : "video"} onOpenAppTab={onOpenAppTab} />
    </div>
  );
}
