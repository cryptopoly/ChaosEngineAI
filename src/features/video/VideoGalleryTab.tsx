import { useEffect, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { Panel } from "../../components/Panel";
import { PageHeaderActions } from "../../components/PageHeaderActions";
import { ProjectFilter, ProjectHeader } from "../../components/ProjectFilter";
import { GalleryListWait } from "../../components/gallery/GalleryListWait";
import { GalleryToolbar, type GalleryLayout } from "../../components/gallery/GalleryToolbar";
import { useGrowingList } from "../../components/gallery/useGrowingList";
import { useGallerySend } from "../../components/gallery/useGallerySend";
import type { FilterChip } from "../../components/FilterChips";
import { useReducedMotion } from "../../hooks/useReducedMotion";
import { ALL_PROJECTS, filterByProject, projectOptions, untaggedCount, type ProjectTagged } from "../../utils/galleryProject";
import { openProjectAt } from "../storyboard/projectRoute";
import type { VideoModelFamily, VideoOutputArtifact } from "../../types";
import type { OutputsLoad } from "../../utils/outputsLoad";
import type { SendItem } from "../storyboard/sendToStoryboardLogic";
import { useSendToStoryboard } from "../storyboard/useSendToStoryboard";
import { modelsPageRequest, type TabRequest } from "../../constants/tabRedirects";
import { requestUpscale, type UpscaleSource } from "../videoupscale/upscaleSource";
import { installedMaker, requestClipSettings } from "./reuseClip";
import { VideoGalleryCard } from "./VideoGalleryCard";

export interface VideoGalleryTabProps {
  videoOutputs: VideoOutputArtifact[];
  /** How the read of `videoOutputs` stands: an empty list means "no clips yet" only once it was read. */
  videoOutputsLoad?: OutputsLoad;
  onReloadVideoOutputs?: () => void;
  /** Which models are here; without it no card offers its settings. */
  videoCatalog?: VideoModelFamily[];
  /** Saved stills, only to count a project's stills in its header. */
  imageOutputs?: ProjectTagged[];
  videoBusy: boolean;
  onActiveTabChange: (tab: TabRequest) => void;
  onOpenVideoStudio: (modelId?: string) => void;
  onRevealPath: (path: string) => void;
  onDeleteVideoArtifact: (artifactId: string) => void;
}

export type VideoGallerySort = "newest" | "oldest";

/** The clips a search and a sort leave: the words are looked for in the prompt, the model and the runtime. */
export function searchAndSortClips(clips: VideoOutputArtifact[], query: string, sort: VideoGallerySort): VideoOutputArtifact[] {
  const words = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const kept = words.length === 0
    ? clips
    : clips.filter((clip) => {
        const text = `${clip.prompt} ${clip.modelName} ${clip.runtimeLabel ?? ""} ${clip.projectName ?? ""}`.toLowerCase();
        return words.every((word) => text.includes(word));
      });
  return [...kept].sort((a, b) => {
    const order = String(a.createdAt ?? "").localeCompare(String(b.createdAt ?? ""));
    return sort === "oldest" ? order : -order;
  });
}

export function VideoGalleryTab({
  videoOutputs,
  videoOutputsLoad = "ready",
  onReloadVideoOutputs,
  videoCatalog = [],
  imageOutputs = [],
  videoBusy,
  onActiveTabChange,
  onOpenVideoStudio,
  onRevealPath,
  onDeleteVideoArtifact,
}: VideoGalleryTabProps) {
  const { t: tStudio, i18n } = useTranslation("studio");
  const [expandedArtifactId, setExpandedArtifactId] = useState<string | null>(null);
  /** The clip whose settings were asked for though its model is not installed. */
  const [makerMissingId, setMakerMissingId] = useState<string | null>(null);
  const reducedMotion = useReducedMotion();
  /** Null until the person says: clips play by themselves unless the system asks for less movement. */
  const [autoPlayChoice, setAutoPlayChoice] = useState<boolean | null>(null);
  const autoPlayVideos = autoPlayChoice ?? !reducedMotion;
  const [layout, setLayout] = useState<GalleryLayout>("grid");
  const [query, setQuery] = useState("");
  const [sort, setSort] = useState<VideoGallerySort>("newest");
  const storyboard = useSendToStoryboard((tab) => onActiveTabChange(tab));
  const send = useGallerySend(storyboard);
  const [projectFilter, setProjectFilter] = useState(ALL_PROJECTS);
  const visibleOutputs = useMemo(
    () => searchAndSortClips(filterByProject(videoOutputs, projectFilter), query, sort),
    [videoOutputs, projectFilter, query, sort],
  );
  const projects = useMemo(() => projectOptions(videoOutputs), [videoOutputs]);
  const picked = projects.find((project) => project.id === projectFilter) ?? null;
  const expandedArtifact = visibleOutputs.find((artifact) => artifact.artifactId === expandedArtifactId) ?? null;
  const { shown, end } = useGrowingList(visibleOutputs);
  const displayedArtifacts = expandedArtifact ? [expandedArtifact] : shown;

  useEffect(() => {
    if (expandedArtifactId && !videoOutputs.some((artifact) => artifact.artifactId === expandedArtifactId)) {
      setExpandedArtifactId(null);
    }
  }, [expandedArtifactId, videoOutputs]);

  const chips: FilterChip[] =
    projectFilter !== ALL_PROJECTS
      ? [
          {
            id: "project",
            label: `${tStudio("galleryProject.filter", { defaultValue: "Project" })}: ${picked?.name ?? tStudio("galleryProject.none", { defaultValue: "No project" })}`,
            onRemove: () => setProjectFilter(ALL_PROJECTS),
          },
        ]
      : [];
  const clearFilters = () => {
    setProjectFilter(ALL_PROJECTS);
    setQuery("");
  };

  const useClipSettings = (artifact: VideoOutputArtifact) => {
    if (!installedMaker(videoCatalog, artifact)) return setMakerMissingId(artifact.artifactId);
    requestClipSettings(artifact);
    onOpenVideoStudio(artifact.modelId);
  };

  return (
    <div className="content-grid image-page-grid">
      <PageHeaderActions>
        <button className="secondary-button" type="button" onClick={() => onOpenVideoStudio()}>
          {tStudio("videoGallery.actions.openStudio", { defaultValue: "Open Studio" })}
        </button>
        <button className="secondary-button" type="button" onClick={() => onActiveTabChange(modelsPageRequest("video", "installed"))}>
          {tStudio("studioKit.models", { defaultValue: "Models" })}
        </button>
      </PageHeaderActions>
      <Panel
        subtitle={
          videoOutputs.length > 0 && videoOutputsLoad === "ready"
            ? tStudio("videoGallery.subtitle.count", {
                defaultValue: "{count, plural, one {# saved clip} other {# saved clips}}",
                count: videoOutputs.length,
              })
            : tStudio("videoGallery.subtitle.empty", { defaultValue: "Saved video renders" })
        }
        className="span-2 gallery-page"
      >
        {videoOutputs.length > 0 ? (
          <GalleryToolbar
            search={{
              value: query,
              onChange: setQuery,
              placeholder: tStudio("videoGallery.toolbar.searchPlaceholder", { defaultValue: "Prompt, model, runtime" }),
            }}
            filters={
              projects.length > 0 ? (
                <ProjectFilter
                  options={projects}
                  value={projectFilter}
                  onChange={setProjectFilter}
                  untagged={untaggedCount(videoOutputs)}
                  total={videoOutputs.length}
                />
              ) : undefined
            }
            chips={chips}
            onClearFilters={clearFilters}
            sort={{
              value: sort,
              onChange: (value) => setSort(value as VideoGallerySort),
              options: [
                { value: "newest", label: tStudio("videoGallery.toolbar.sortNewest", { defaultValue: "Newest first" }) },
                { value: "oldest", label: tStudio("videoGallery.toolbar.sortOldest", { defaultValue: "Oldest first" }) },
              ],
            }}
            layout={layout}
            onLayoutChange={setLayout}
            extra={
              <label className="gallery-toolbar__toggle video-gallery-autoplay-toggle">
                <input
                  type="checkbox"
                  checked={autoPlayVideos}
                  onChange={(event) => setAutoPlayChoice(event.target.checked)}
                />
                <span>{tStudio("videoGallery.actions.autoPlay", { defaultValue: "Auto-play" })}</span>
              </label>
            }
          />
        ) : null}
        {picked ? (
          <ProjectHeader
            name={picked.name}
            counts={{ stills: imageOutputs.filter((still) => still.projectId === picked.id).length, clips: picked.count }}
            onOpen={
              storyboard.enabled
                ? () => {
                    openProjectAt(picked.id, "pictures");
                    void onActiveTabChange("storyboard");
                  }
                : undefined
            }
          />
        ) : null}
        {videoOutputsLoad !== "ready" ? (
          <GalleryListWait
            load={videoOutputsLoad}
            loading={tStudio("videoGallery.empty.loading", { defaultValue: "Loading your saved clips..." })}
            failed={tStudio("videoGallery.empty.failed", { defaultValue: "Your saved clips could not be loaded." })}
            above={videoOutputs.length > 0}
            onRetry={onReloadVideoOutputs}
          />
        ) : null}
        {videoOutputs.length === 0 && videoOutputsLoad !== "ready" ? null : videoOutputs.length === 0 ? (
          <div className="empty-state image-empty-state">
            <p>
              {tStudio("videoGallery.empty.body", {
                defaultValue:
                  "No video outputs yet. Load a model in the Studio and generate a clip — finished renders will land here.",
              })}
            </p>
            <div className="button-row" style={{ marginTop: 12 }}>
              <button className="secondary-button" type="button" onClick={() => onOpenVideoStudio()}>
                {tStudio("videoGallery.empty.openStudio", { defaultValue: "Open Video Studio" })}
              </button>
            </div>
          </div>
        ) : visibleOutputs.length === 0 ? (
          <div className="empty-state image-empty-state">
            <p>{tStudio("videoGallery.empty.noMatches", { defaultValue: "No saved clip matches the search and filters." })}</p>
            <div className="button-row" style={{ marginTop: 12 }}>
              <button className="secondary-button" type="button" onClick={clearFilters}>
                {tStudio("galleryProject.toolbar.clear", { defaultValue: "Clear filters" })}
              </button>
            </div>
          </div>
        ) : (
          <div
            className={`gallery-grid${expandedArtifact ? " gallery-grid--single video-gallery-expanded" : layout === "list" ? " gallery-grid--list" : ""}`}
            role="list"
          >
            {displayedArtifacts.map((artifact) => {
              const item = artifact.videoPath ? clipItem(artifact) : null;
              return (
                <div role="listitem" key={artifact.metadataPath ?? artifact.artifactId}>
                  <VideoGalleryCard
                    artifact={artifact}
                    videoBusy={videoBusy}
                    expanded={expandedArtifactId === artifact.artifactId}
                    // A list is for scanning: its clips play when asked, not by themselves.
                    autoPlay={autoPlayVideos && (layout === "grid" || expandedArtifactId === artifact.artifactId)}
                    locale={i18n.language}
                    onToggleExpanded={(artifactId) => {
                      setExpandedArtifactId((current) => (current === artifactId ? null : artifactId));
                    }}
                    onRevealPath={onRevealPath}
                    onDelete={onDeleteVideoArtifact}
                    onUseSettings={videoCatalog.length > 0 ? () => useClipSettings(artifact) : undefined}
                    notice={
                      makerMissingId === artifact.artifactId
                        ? tStudio("videoStudio.result.modelNotInstalled", {
                            defaultValue: "{name}, which made this clip, is not installed or cannot run here, so its settings were not applied.",
                            name: artifact.modelName,
                          })
                        : undefined
                    }
                    onUpscale={() => {
                      requestUpscale(upscaleSourceOf(artifact));
                      onActiveTabChange("video-upscale");
                    }}
                    menuExtra={send.menuItem(artifact.artifactId, item)}
                    footer={send.footer(artifact.artifactId, item)}
                  />
                </div>
              );
            })}
          </div>
        )}
        {end && !expandedArtifact ? <div ref={end} aria-hidden="true" /> : null}
      </Panel>
    </div>
  );
}

/** What "Upscale this" hands the Upscale tab: the file, the clip (for its preview) and its size. */
export function upscaleSourceOf(artifact: VideoOutputArtifact): UpscaleSource {
  return { path: artifact.videoPath as string, artifactId: artifact.artifactId, width: artifact.width, height: artifact.height };
}

/** What the Use in storyboard menu sends for a saved clip. */
function clipItem(artifact: VideoOutputArtifact): SendItem {
  return { kind: "video", path: artifact.videoPath as string, prompt: artifact.prompt, seconds: artifact.clipDurationSeconds };
}
