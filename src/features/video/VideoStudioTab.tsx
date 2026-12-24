/**
 * Video Studio: describe a clip, pick its shape, size and length, press Generate, watch it. The
 * form sits on the left with the cost strip pinned under it and the latest clip on the right
 * (D0173); settings changed less often live in two closed groups (D0175). This file only arranges
 * the page: what the model can do comes from `useVideoStudioModel`, the verdict on the run from
 * `useVideoStudioRun`, and each part of the form from its own sibling module.
 */
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { ActionMenu } from "../../components/ActionMenu";
import { Disclosure } from "../../components/Disclosure";
import { PageHeaderActions } from "../../components/PageHeaderActions";
import { RunningElsewhere } from "../../components/RunningElsewhere";
import { StudioShell } from "../../components/StudioShell";
import { readDisclosures } from "../../components/studioDisclosureMemory";
import { modelsPageRequest } from "../../constants/tabRedirects";
import { VIDEO_ASPECTS } from "../../utils/sizePresets";
import { useVideoStudioGroups } from "./useVideoStudioGroups";
import { useVideoStudioModel } from "./useVideoStudioModel";
import { useVideoStudioRun } from "./useVideoStudioRun";
import { VideoStudioBasics } from "./VideoStudioBasics";
import { VideoStudioEstimate } from "./VideoStudioEstimate";
import { VideoStudioExpert } from "./VideoStudioExpert";
import { VideoStudioAttention, VideoStudioModelBar } from "./VideoStudioModelBar";
import { VideoStudioMoreOptions } from "./VideoStudioMoreOptions";
import { VideoStudioResult } from "./VideoStudioResult";
import { videoMenuItems } from "./videoMenu";
import { lengthChoices, offeredLengths, offeredResolutions } from "./videoStudioFit";
import type { VideoStudioTabProps } from "./videoStudioProps";
import "./videoStudio.css";

export type { VideoStudioTabProps } from "./videoStudioProps";

const STUDIO_ID = "video";

export function VideoStudioTab(props: VideoStudioTabProps) {
  const { t } = useTranslation("studio");
  const model = useVideoStudioModel(props);
  const run = useVideoStudioRun(props, model);
  const groups = useVideoStudioGroups(props, model);
  const variant = props.selectedVideoVariant;

  // Only what this model can make on this computer is offered as a tile (D0174).
  const sizes = offeredResolutions({
    aspect: model.activeVideoAspect ?? VIDEO_ASPECTS[0],
    limit: model.videoSizeLimit,
    riskFor: (size) => (variant ? run.riskAt(size, props.videoNumFrames) : "safe"),
    activeId: model.activeVideoResolution?.id,
  });
  const lengths = offeredLengths({
    fps: props.videoFps,
    choices: lengthChoices(variant?.defaultDurationSeconds),
    grid: variant,
    riskFor: (frames) => (variant ? run.riskAt({ width: props.videoWidth, height: props.videoHeight }, frames) : "safe"),
  });
  const runnable = variant ? sizes.tiles.filter((tile) => run.riskAt(tile, props.videoNumFrames) !== "danger") : [];
  const largestSize = runnable.length > 0 ? runnable[runnable.length - 1] : null;

  // More options opens itself when a vocal for lip sync is attached (from here or from a project).
  const hasVocal = Boolean(variant?.lipSync && props.videoLipSync?.audioPath);
  const [optionsOpen, setOptionsOpen] = useState<boolean>(() => Boolean(readDisclosures(STUDIO_ID).options) || hasVocal);
  useEffect(() => {
    if (hasVocal) setOptionsOpen(true);
  }, [hasVocal]);
  // The LTX-2.3 MLX engine's install banner knows whether that engine is missing; the status line says it too.
  const [ltx2Missing, setLtx2Missing] = useState(false);
  // Nothing installed (the catalogue answered and lists none here): the empty-state card is the form, so sizes,
  // lengths and options that cannot run do not sit live under it.
  const formShown = model.hasAnyInstalled || Boolean(props.catalogLoading) || props.videoCatalog.length === 0;

  // The less-used model actions live in one menu beside Models and Gallery, in the page header.
  const headerMenuItems = videoMenuItems(
    t as unknown as (key: string, options: Record<string, unknown>) => string,
    {
      selected: variant,
      loadedVariant: props.loadedVideoVariant,
      isDownloaded: model.isDownloaded,
      selectedLoaded: props.selectedVideoLoaded,
      videoBusy: props.videoBusy,
      realGenerationAvailable: props.videoRuntimeStatus.realGenerationAvailable,
    },
    { openLink: props.onOpenExternalUrl, preload: props.onPreloadVideoModel, unload: props.onUnloadVideoModel },
  );

  return (
    <div className="content-grid image-page-grid video-studio-page">
      <PageHeaderActions>
        <div className="button-row">
          <button className="secondary-button" type="button" onClick={() => props.onActiveTabChange(modelsPageRequest("video"))}>
            {t("studioKit.models", { defaultValue: "Models" })}
          </button>
          <button className="secondary-button" type="button" onClick={() => props.onActiveTabChange("video-gallery")}>
            {t("videoStudio.header.gallery", { defaultValue: "Gallery" })}
          </button>
          {headerMenuItems.length > 0 ? (
            <ActionMenu label={t("studioKit.moreActions", { defaultValue: "More actions" })} items={headerMenuItems} />
          ) : null}
        </div>
      </PageHeaderActions>
      <RunningElsewhere kind="video" ownRunActive={props.videoBusy} className="span-2" />
      <div className="span-2 video-studio">
        <StudioShell
          studioId={STUDIO_ID}
          layout="split"
          header={<VideoStudioModelBar p={props} m={model} largestSize={largestSize} ltx2Missing={ltx2Missing} />}
          inputs={
            <>
              {/* An engine is of no use before the model it runs, and nobody has chosen one yet (FS-20). */}
              {formShown ? <VideoStudioAttention p={props} m={model} onLtx2MissingChange={setLtx2Missing} /> : null}
              {formShown ? (
                <VideoStudioBasics p={props} m={model} run={run} sizes={sizes} lengths={lengths} onCustomLength={() => setOptionsOpen(true)} />
              ) : null}
            </>
          }
          options={
            formShown ? (
            <Disclosure
              id="options"
              title={t("videoStudio.groups.more", { defaultValue: "More options" })}
              summary={groups.options.summary}
              changed={groups.options.changed}
              onReset={groups.options.reset}
              open={optionsOpen}
              onToggle={setOptionsOpen}
            >
              <VideoStudioMoreOptions p={props} m={model} vocal={run.vocal} />
            </Disclosure>
            ) : undefined
          }
          expert={
            formShown ? (
            <Disclosure
              id="expert"
              title={t("disclosure.expert", { defaultValue: "Expert" })}
              summary={groups.expert.summary}
              changed={groups.expert.changed}
              onReset={groups.expert.reset}
            >
              <VideoStudioExpert p={props} m={model} />
            </Disclosure>
            ) : undefined
          }
          estimate={formShown ? <VideoStudioEstimate p={props} m={model} run={run} /> : undefined}
          results={<VideoStudioResult p={props} hasModels={model.hasAnyInstalled} />}
        />
      </div>
    </div>
  );
}
