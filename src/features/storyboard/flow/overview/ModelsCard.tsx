/**
 * "Models" on Overview (studio flow, WP1): one place for every model the film uses, stored in the project's defaults
 * (schema 4): the writer (`chatModel`, null is the loaded chat model), pictures (`imageModel`, also the final pass, so a
 * film has one picture model, D0243), clips (`videoModel`), music (`musicModel`, "none" is no music), effects
 * (`soundModel`, "none" is the clips' own sound only) and the voice. Automatic picks the model the catalogue advises;
 * a picture model that takes no reference pictures gets the warning and the model that keeps a look on offer.
 */
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import type { LeadReady } from "../../../../api/storyboardLead";
import type { MusicModelVariant, StoryboardProject } from "../../../../types";
import { audioChoices, isReady, useAudioModels } from "./audioModels";
import { hasCast } from "../../castLock";
import { FilmModelAdvice } from "../../FilmModelAdvice";
import type { PlanChatDeps } from "../../planChatDeps";
import { ModelSelect, stillLabels, type ModelChoice, type TFn } from "../../ProjectDefaultsPanel";
import type { ProjectAppTab } from "../../ProjectShell";
import { useStillModels } from "../../useStillModels";
import type { UseStoryboardResult } from "../../useStoryboard";
import { VoicePicker } from "../../VoicePicker";
import { WaitingModelNote } from "../../WaitingModelHelp";
import { Icon } from "./icons";

export interface ModelsCardProps {
  story: UseStoryboardResult;
  project: StoryboardProject;
  imageModels: ModelChoice[];
  videoModels: ModelChoice[];
  chat: PlanChatDeps;
  onOpenAppTab?: (tab: ProjectAppTab, search?: string) => void;
  /** The ready check: which model waits for its engine. */
  ready?: LeadReady | null;
  /** Changes when the header's Project settings asks for the models: the card comes into view. */
  openRequest?: number;
  /** False while the lead's "Before we start" list is on screen: it carries the words-only notice already. */
  adviceNotice?: boolean;
}

export function ModelsCard({ story, project, imageModels, videoModels, chat, onOpenAppTab, ready, openRequest, adviceNotice = true }: ModelsCardProps) {
  const { t } = useTranslation("studio");
  const tf = t as unknown as TFn;
  const d = project.defaults;
  const busy = story.busy;
  const set = (defaults: Record<string, unknown>) => void story.op("edit_project", { defaults });
  const cast = hasCast(project);
  const stills = useStillModels(d.width, d.height, true, cast);
  const pictures = stillLabels(tf, stills, d.imageModel, "fast");
  const secondsOf = (id: string) => stills?.models.find((m) => m.id === id)?.secondsPerStill ?? null;
  const audio = useAudioModels();
  const notInstalled = (name: string) => t("flow.overview.models.notInstalled", { defaultValue: "{name} (not installed)", name });

  // The film's own model is not on this computer: gone from the catalogue, or not downloaded.
  const waiting = (line: "pictures" | "clips") => ready?.lines.find((entry) => entry.id === line)?.waiting;
  const lostName = (line: "pictures" | "clips") => (waiting(line)?.absent === "not-offered" ? waiting(line)?.name : undefined);
  const toGet = (line: "pictures" | "clips") => waiting(line)?.absent === "not-installed";

  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => {
    if (!openRequest) return;
    heading.current?.scrollIntoView?.({ block: "nearest" });
    heading.current?.focus({ preventScroll: true });
  }, [openRequest]);

  // The writer: null is the loaded chat model; a chosen one that is not loaded can be loaded from here.
  const loaded = chat.loadedChatModel ?? null;
  const writers: ModelChoice[] = (chat.chatModels ?? []).map((m) => ({ id: m.key, name: m.label }));
  const writer = d.chatModel ? (chat.chatModels ?? []).find((m) => m.key === d.chatModel) : undefined;
  const writerLoaded = !d.chatModel || (writer && loaded !== null && (loaded === writer.label || loaded === writer.key));
  const [loading, setLoading] = useState(false);
  async function loadWriter() {
    if (!writer || !chat.onLoadChatModel) return;
    setLoading(true);
    try {
      await chat.onLoadChatModel(writer.key);
    } finally {
      setLoading(false);
    }
  }

  const musicRows = audio?.music ?? [];
  const soundRows = audio?.sound ?? [];
  const automaticOf = (rows: MusicModelVariant[]) => {
    if (audio === null) return t("board.defaults.automaticName", { defaultValue: "Automatic" }); // not known yet
    const ready = rows.find(isReady);
    return ready
      ? t("flow.overview.models.automaticNamed", { defaultValue: "Automatic ({name})", name: ready.name })
      : t("flow.overview.models.automaticNone", { defaultValue: "Automatic (none installed yet)" });
  };
  const noneInstalled = (rows: MusicModelVariant[]) => audio !== null && !rows.some(isReady);
  // Pictures and Clips with nothing installed say so, as Music and Effects do (design review m5).
  const noneYet = t("flow.overview.models.automaticNone", { defaultValue: "Automatic (none installed yet)" });
  // Every row with nothing installed has the same way to get one (STUDIO-8).
  const getModel = (tab: ProjectAppTab, kind: string) => (onOpenAppTab ? (
    <div className="flow-overview__actions">
      <button type="button" className="secondary-button" data-testid={`get-model-${tab}`}
        aria-label={t("flow.overview.models.getModelFor", { defaultValue: "Get a model for {kind}", kind })}
        onClick={() => onOpenAppTab(tab)}>
        {t("flow.overview.models.getModel", { defaultValue: "Get a model" })}
      </button>
    </div>
  ) : null);
  const kinds = {
    writer: t("flow.overview.models.writer", { defaultValue: "Writer" }),
    pictures: t("flow.overview.models.pictures", { defaultValue: "Pictures" }),
    clips: t("flow.overview.models.clips", { defaultValue: "Clips" }),
    music: t("flow.overview.models.music", { defaultValue: "Music" }),
    effects: t("flow.overview.models.effects", { defaultValue: "Effects" }),
  };

  return (
    <section className="flow-card" aria-labelledby="flow-overview-models">
      <div className="flow-card__head">
        <h3 id="flow-overview-models" ref={heading} tabIndex={-1}>{t("flow.overview.models.title", { defaultValue: "Models" })}</h3>
        <span className="muted-text">{t("flow.overview.models.subtitle", { defaultValue: "One place for every model the film uses." })}</span>
      </div>

      <div className="flow-model-row" data-kind="writer">
        <ModelSelect icon={<Icon name="pen" />} label={kinds.writer}
          value={d.chatModel ?? null} choices={writers} disabled={busy} onChange={(id) => set({ chatModel: id })}
          automaticLabel={loaded
            ? t("flow.overview.models.writerLoaded", { defaultValue: "The loaded chat model ({name})", name: loaded })
            : t("flow.overview.models.writerNone", { defaultValue: "The loaded chat model (none loaded)" })} />
        <p className="muted-text">{t("flow.overview.models.writerNote", { defaultValue: "Writes when you ask: the brief, the style, the cast, the shots, the music." })}</p>
        {!writerLoaded && writer && chat.onLoadChatModel ? (
          <div className="flow-overview__actions">
            <button type="button" className="secondary-button" disabled={loading} onClick={() => void loadWriter()}>
              {loading
                ? t("flow.overview.models.loading", { defaultValue: "Loading…" })
                : t("flow.overview.models.load", { defaultValue: "Load {model}", model: writer.label })}
            </button>
          </div>
        ) : null}
        {writers.length === 0 ? getModel("chat-models", kinds.writer) : null}
      </div>

      <div className="flow-model-row" data-kind="pictures">
        <ModelSelect icon={<Icon name="image" />} label={kinds.pictures}
          value={d.imageModel} choices={imageModels} disabled={busy} lostName={lostName("pictures")}
          onChange={(id) => set({ imageModel: id, finalImageModel: id })}
          automaticLabel={pictures.automaticLabel ?? (imageModels.length === 0 ? noneYet : undefined)} secondsOf={secondsOf} hint={pictures.hint} />
        <FilmModelAdvice kind="image" automaticHint={false} value={d.imageModel} other={d.videoModel} cast={cast} notice={adviceNotice}
          onPick={(id) => set({ imageModel: id, finalImageModel: id })} />
        <WaitingModelNote ready={ready} line="pictures" chosen={Boolean(d.imageModel)} onOpenAppTab={onOpenAppTab} />
        {imageModels.length === 0 || toGet("pictures") ? getModel("image-models", kinds.pictures) : null}
      </div>

      <div className="flow-model-row" data-kind="clips">
        <ModelSelect icon={<Icon name="video" />} label={kinds.clips}
          value={d.videoModel} choices={videoModels} disabled={busy} lostName={lostName("clips")} onChange={(id) => set({ videoModel: id })}
          automaticLabel={videoModels.length === 0 ? noneYet : undefined} />
        <FilmModelAdvice kind="video" value={d.videoModel} other={d.imageModel} notice={adviceNotice} onPick={(id) => set({ videoModel: id })} />
        <WaitingModelNote ready={ready} line="clips" chosen={Boolean(d.videoModel)} onOpenAppTab={onOpenAppTab} />
        {videoModels.length === 0 || toGet("clips") ? getModel("video-models", kinds.clips) : null}
      </div>

      <div className="flow-model-row" data-kind="music">
        <ModelSelect icon={<Icon name="music" />} label={kinds.music}
          value={d.musicModel ?? null} disabled={busy} onChange={(id) => set({ musicModel: id })}
          automaticLabel={automaticOf(musicRows)}
          choices={[...audioChoices(musicRows, d.musicModel, notInstalled), { id: "none", name: t("flow.overview.models.noMusic", { defaultValue: "No music" }) }]} />
        <p className="muted-text">
          {d.musicModel === "none"
            ? t("flow.overview.models.noMusicNote", { defaultValue: "The film has no music." })
            : t("flow.overview.models.musicNote", { defaultValue: "A score from a few words, made on the Timeline step, as long as the film and faded out at the end." })}
        </p>
        {d.musicModel !== "none" && noneInstalled(musicRows) ? getModel("music-models", kinds.music) : null}
      </div>

      <div className="flow-model-row" data-kind="effects">
        <ModelSelect icon={<Icon name="wave" />} label={kinds.effects}
          value={d.soundModel ?? null} disabled={busy} onChange={(id) => set({ soundModel: id })}
          automaticLabel={automaticOf(soundRows)}
          choices={[...audioChoices(soundRows, d.soundModel, notInstalled), { id: "none", name: t("flow.overview.models.clipSoundOnly", { defaultValue: "Clip sound only" }) }]} />
        <p className="muted-text">
          {d.soundModel === "none"
            ? t("flow.overview.models.clipSoundOnlyNote", { defaultValue: "Only the sound the clips come with." })
            : t("flow.overview.models.effectsNote", { defaultValue: "Sound effects you describe, and each scene's ambience." })}
        </p>
        {d.soundModel !== "none" && noneInstalled(soundRows) ? getModel("music-models", kinds.effects) : null}
      </div>

      <div className="flow-model-row" data-kind="voice">
        {/* One name for the voice of a line with no speaker on every step: the Narrator (polish review M3). */}
        <VoicePicker value={d.voice} disabled={busy} onChange={(voice) => set({ voice })}
          label={t("flow.overview.models.narrator", { defaultValue: "Narrator's voice" })}
          automaticLabel={t("flow.overview.models.narratorAutomatic", { defaultValue: "Automatic: picked when the lines are spoken" })} />
        <p className="muted-text">{t("flow.overview.models.narratorNote", { defaultValue: "Reads the lines that have no speaker. Each character's own voice is set on Cast." })}</p>
        {onOpenAppTab ? (
          <div className="flow-overview__actions">
            <button type="button" className="secondary-button" onClick={() => onOpenAppTab("voice-models")}>
              {t("flow.overview.models.openVoice", { defaultValue: "Open Voice Models" })}
            </button>
          </div>
        ) : null}
      </div>
    </section>
  );
}
