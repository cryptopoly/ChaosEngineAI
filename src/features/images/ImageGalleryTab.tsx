import { useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { ProjectFilter, ProjectHeader } from "../../components/ProjectFilter";
import { ALL_PROJECTS, filterByProject, projectOptions, untaggedCount, type ProjectTagged } from "../../utils/galleryProject";
import { openProjectAt } from "../storyboard/projectRoute";
import { HiddenRunPlace } from "../../components/HiddenRun";
import { Panel } from "../../components/Panel";
import { ImageOutputCard } from "../../components/ImageOutputCard";
import { PageHeaderActions } from "../../components/PageHeaderActions";
import { GalleryListWait } from "../../components/gallery/GalleryListWait";
import { GalleryToolbar, type GalleryLayout } from "../../components/gallery/GalleryToolbar";
import { useGrowingList } from "../../components/gallery/useGrowingList";
import { useFocusAfterDelete } from "../../components/gallery/useFocusAfterDelete";
import { useGallerySend } from "../../components/gallery/useGallerySend";
import type { FilterChip } from "../../components/FilterChips";
import type { SendItem } from "../storyboard/sendToStoryboardLogic";
import { useSendToStoryboard } from "../storyboard/useSendToStoryboard";
import type {
  ImageModelFamily,
  ImageOutputArtifact,
} from "../../types";
import type {
  ImageGalleryRuntimeFilter,
  ImageGalleryOrientationFilter,
  ImageGallerySort,
} from "../../types/image";
import { modelsPageRequest, type TabRequest } from "../../constants/tabRedirects";
import type { OutputsLoad } from "../../utils/outputsLoad";
import { canUpscale } from "../image/upscaleLogic";

export interface ImageGalleryTabProps {
  imageOutputs: ImageOutputArtifact[];
  /** How the read of `imageOutputs` stands: an empty list means "no images yet" only once it was read. */
  imageOutputsLoad?: OutputsLoad;
  onReloadImageOutputs?: () => void;
  /** Saved clips, only to count a project's clips in its header. */
  videoOutputs?: ProjectTagged[];
  filteredImageOutputs: ImageOutputArtifact[];
  imageCatalog: ImageModelFamily[];
  imageBusy: boolean;
  imageGallerySearchInput: string;
  onImageGallerySearchInputChange: (value: string) => void;
  imageGalleryModelFilter: string;
  onImageGalleryModelFilterChange: (value: string) => void;
  imageGalleryRuntimeFilter: ImageGalleryRuntimeFilter;
  onImageGalleryRuntimeFilterChange: (value: ImageGalleryRuntimeFilter) => void;
  imageGalleryOrientationFilter: ImageGalleryOrientationFilter;
  onImageGalleryOrientationFilterChange: (value: ImageGalleryOrientationFilter) => void;
  imageGallerySort: ImageGallerySort;
  onImageGallerySortChange: (value: ImageGallerySort) => void;
  imageGalleryModelOptions: { id: string; name: string }[];
  imageGalleryRealCount: number;
  imageGalleryPlaceholderCount: number;
  imageGalleryWarningCount: number;
  onActiveTabChange: (tab: TabRequest) => void;
  onOpenImageStudio: (modelId?: string) => void;
  onResetImageGalleryFilters: () => void;
  onOpenExternalUrl: (url: string) => void;
  onUseSameImageSettings: (artifact: ImageOutputArtifact, closeModal?: boolean) => void;
  onVaryImageSeed: (artifact: ImageOutputArtifact) => void;
  onRevealPath: (path: string) => void;
  onDeleteImageArtifact: (id: string) => void;
  /** Opens the Upscale dialog: on this picture, or empty so a file can be picked. */
  onUpscaleImage: (artifact?: ImageOutputArtifact) => void;
}

/** What the Use in storyboard menu sends for a saved image. */
function imageItem(artifact: ImageOutputArtifact): SendItem {
  return { kind: "image", path: artifact.imagePath as string, prompt: artifact.prompt };
}

export function ImageGalleryTab({
  imageOutputs,
  imageOutputsLoad = "ready",
  onReloadImageOutputs,
  videoOutputs = [],
  filteredImageOutputs: hookFilteredImageOutputs,
  imageCatalog,
  imageBusy,
  imageGallerySearchInput,
  onImageGallerySearchInputChange,
  imageGalleryModelFilter,
  onImageGalleryModelFilterChange,
  imageGalleryRuntimeFilter,
  onImageGalleryRuntimeFilterChange,
  imageGalleryOrientationFilter,
  onImageGalleryOrientationFilterChange,
  imageGallerySort,
  onImageGallerySortChange,
  imageGalleryModelOptions,
  imageGalleryRealCount,
  imageGalleryPlaceholderCount,
  imageGalleryWarningCount,
  onActiveTabChange,
  onOpenImageStudio,
  onResetImageGalleryFilters: resetHookFilters,
  onOpenExternalUrl,
  onUseSameImageSettings,
  onVaryImageSeed,
  onRevealPath,
  onDeleteImageArtifact,
  onUpscaleImage,
}: ImageGalleryTabProps) {
  const { t: tStudio, i18n } = useTranslation("studio");
  const storyboard = useSendToStoryboard((tab) => onActiveTabChange(tab));
  const send = useGallerySend(storyboard);
  const [layout, setLayout] = useState<GalleryLayout>("grid");
  const [projectFilter, setProjectFilter] = useState(ALL_PROJECTS);
  const filteredImageOutputs = filterByProject(hookFilteredImageOutputs, projectFilter);
  const { shown, end } = useGrowingList(filteredImageOutputs);
  const focusAfterDelete = useFocusAfterDelete();
  const projects = useMemo(() => projectOptions(imageOutputs), [imageOutputs]);
  const picked = projects.find((project) => project.id === projectFilter) ?? null;
  const onResetImageGalleryFilters = () => {
    setProjectFilter(ALL_PROJECTS);
    resetHookFilters();
  };

  const modelLabel = tStudio("imageGallery.toolbar.model", { defaultValue: "Model" });
  const runtimeLabel = tStudio("imageGallery.toolbar.runtime", { defaultValue: "Runtime" });
  const frameLabel = tStudio("imageGallery.toolbar.frame", { defaultValue: "Frame" });
  // The counts the old header block showed as badges now sit on the choices they belong to.
  const counted = (label: string, count: number) => (count > 0 ? `${label} (${count.toLocaleString(i18n.language)})` : label);
  const runtimeOptions: Array<{ value: ImageGalleryRuntimeFilter; label: string }> = [
    { value: "all", label: tStudio("imageGallery.toolbar.allRuntimes", { defaultValue: "All runtimes" }) },
    { value: "diffusers", label: counted(tStudio("imageGallery.toolbar.runtimeReal", { defaultValue: "Real engine" }), imageGalleryRealCount) },
    { value: "placeholder", label: counted(tStudio("imageGallery.toolbar.runtimePlaceholder", { defaultValue: "Placeholder" }), imageGalleryPlaceholderCount) },
    { value: "warning", label: counted(tStudio("imageGallery.toolbar.runtimeWithNotes", { defaultValue: "With notes" }), imageGalleryWarningCount) },
  ];
  const frameOptions: Array<{ value: ImageGalleryOrientationFilter; label: string }> = [
    { value: "all", label: tStudio("imageGallery.toolbar.allFrames", { defaultValue: "All frames" }) },
    { value: "square", label: tStudio("imageGallery.toolbar.frameSquare", { defaultValue: "Square" }) },
    { value: "portrait", label: tStudio("imageGallery.toolbar.framePortrait", { defaultValue: "Portrait" }) },
    { value: "landscape", label: tStudio("imageGallery.toolbar.frameLandscape", { defaultValue: "Landscape" }) },
  ];
  const chips: FilterChip[] = [];
  if (imageGalleryModelFilter !== "all") {
    const name = imageGalleryModelOptions.find((option) => option.id === imageGalleryModelFilter)?.name ?? imageGalleryModelFilter;
    chips.push({ id: "model", label: `${modelLabel}: ${name}`, onRemove: () => onImageGalleryModelFilterChange("all") });
  }
  if (imageGalleryRuntimeFilter !== "all") {
    const name = runtimeOptions.find((option) => option.value === imageGalleryRuntimeFilter)?.label ?? imageGalleryRuntimeFilter;
    chips.push({ id: "runtime", label: `${runtimeLabel}: ${name}`, onRemove: () => onImageGalleryRuntimeFilterChange("all") });
  }
  if (imageGalleryOrientationFilter !== "all") {
    const name = frameOptions.find((option) => option.value === imageGalleryOrientationFilter)?.label ?? imageGalleryOrientationFilter;
    chips.push({ id: "frame", label: `${frameLabel}: ${name}`, onRemove: () => onImageGalleryOrientationFilterChange("all") });
  }
  if (projectFilter !== ALL_PROJECTS) {
    chips.push({
      id: "project",
      label: `${tStudio("galleryProject.filter", { defaultValue: "Project" })}: ${picked?.name ?? tStudio("galleryProject.none", { defaultValue: "No project" })}`,
      onRemove: () => setProjectFilter(ALL_PROJECTS),
    });
  }

  return (
    <div className="content-grid image-page-grid">
      <PageHeaderActions>
        <button className="secondary-button" type="button" disabled={imageBusy} onClick={() => onUpscaleImage()}>
          {tStudio("imageUpscale.actionFile", { defaultValue: "Upscale an image…" })}
        </button>
        <button className="secondary-button" type="button" onClick={() => onOpenImageStudio()}>
          {tStudio("imageGallery.actions.openStudio", { defaultValue: "Open Studio" })}
        </button>
        <button className="secondary-button" type="button" onClick={() => onActiveTabChange(modelsPageRequest("image", "installed"))}>
          {tStudio("studioKit.models", { defaultValue: "Models" })}
        </button>
      </PageHeaderActions>
      <Panel
        subtitle={imageOutputs.length > 0 && imageOutputsLoad === "ready"
          ? tStudio("imageGallery.subtitle.count", {
              defaultValue:
                "{filtered, number} of {total, plural, one {# saved output} other {# saved outputs}}",
              filtered: filteredImageOutputs.length,
              total: imageOutputs.length,
            })
          : tStudio("imageGallery.subtitle.empty", {
              defaultValue: "Saved generations, filters, and quick reuse actions",
            })}
        className="span-2 image-gallery-page-panel gallery-page"
      >
        <HiddenRunPlace kind="image" />
        {imageOutputs.length > 0 ? (
          <GalleryToolbar
            search={{
              value: imageGallerySearchInput,
              onChange: onImageGallerySearchInputChange,
              placeholder: tStudio("imageGallery.toolbar.searchPlaceholder", { defaultValue: "Prompt, model, runtime note" }),
            }}
            filters={
              <>
                <label>
                  {modelLabel}
                  <select
                    className="text-input"
                    value={imageGalleryModelFilter}
                    onChange={(event) => onImageGalleryModelFilterChange(event.target.value)}
                  >
                    <option value="all">{tStudio("imageGallery.toolbar.allModels", { defaultValue: "All models" })}</option>
                    {imageGalleryModelOptions.map((option) => (
                      <option key={option.id} value={option.id}>
                        {option.name}
                      </option>
                    ))}
                  </select>
                </label>
                <label>
                  {runtimeLabel}
                  <select
                    className="text-input"
                    value={imageGalleryRuntimeFilter}
                    onChange={(event) => onImageGalleryRuntimeFilterChange(event.target.value as ImageGalleryRuntimeFilter)}
                  >
                    {runtimeOptions.map((option) => (
                      <option key={option.value} value={option.value}>
                        {option.label}
                      </option>
                    ))}
                  </select>
                </label>
                <label>
                  {frameLabel}
                  <select
                    className="text-input"
                    value={imageGalleryOrientationFilter}
                    onChange={(event) => onImageGalleryOrientationFilterChange(event.target.value as ImageGalleryOrientationFilter)}
                  >
                    {frameOptions.map((option) => (
                      <option key={option.value} value={option.value}>
                        {option.label}
                      </option>
                    ))}
                  </select>
                </label>
                <ProjectFilter
                  options={projects}
                  value={projectFilter}
                  onChange={setProjectFilter}
                  untagged={untaggedCount(imageOutputs)}
                  total={imageOutputs.length}
                />
              </>
            }
            chips={chips}
            onClearFilters={onResetImageGalleryFilters}
            sort={{
              value: imageGallerySort,
              onChange: (value) => onImageGallerySortChange(value as ImageGallerySort),
              options: [
                { value: "newest", label: tStudio("imageGallery.toolbar.sortNewest", { defaultValue: "Newest first" }) },
                { value: "oldest", label: tStudio("imageGallery.toolbar.sortOldest", { defaultValue: "Oldest first" }) },
              ],
            }}
            layout={layout}
            onLayoutChange={setLayout}
          />
        ) : null}

        {picked ? (
          <ProjectHeader
            name={picked.name}
            counts={{ stills: picked.count, clips: videoOutputs.filter((clip) => clip.projectId === picked.id).length }}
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

        {imageOutputsLoad !== "ready" ? (
          <GalleryListWait
            load={imageOutputsLoad}
            loading={tStudio("imageGallery.empty.loading", { defaultValue: "Loading your saved images..." })}
            failed={tStudio("imageGallery.empty.failed", { defaultValue: "Your saved images could not be loaded." })}
            above={imageOutputs.length > 0}
            onRetry={onReloadImageOutputs}
          />
        ) : null}
        {imageOutputs.length === 0 && imageOutputsLoad !== "ready" ? null : filteredImageOutputs.length === 0 ? (
          <div className="empty-state image-empty-state">
            <div className="image-empty-state-copy">
              <p>
                {imageOutputs.length === 0
                  ? tStudio("imageGallery.empty.firstGeneration", {
                      defaultValue:
                        "No images yet. Images you generate in Image Studio are saved here.",
                    })
                  : tStudio("imageGallery.empty.noMatches", {
                      defaultValue:
                        "No saved images match the current filters yet. Try broadening the search or clearing one of the filters.",
                    })}
              </p>
              <div className="button-row">
                {imageOutputs.length === 0 ? (
                  <button className="secondary-button" type="button" onClick={() => onOpenImageStudio()}>
                    {tStudio("imageGallery.empty.openStudio", { defaultValue: "Open Studio" })}
                  </button>
                ) : (
                  <button className="secondary-button" type="button" onClick={onResetImageGalleryFilters}>
                    {tStudio("imageGallery.toolbar.clearFilters", { defaultValue: "Clear filters" })}
                  </button>
                )}
              </div>
            </div>
          </div>
        ) : (
          <div className={`gallery-grid${layout === "list" ? " gallery-grid--list" : ""}`} role="list">
            {shown.map((artifact, index) => {
              const item = artifact.imagePath ? imageItem(artifact) : null;
              return (
                <div role="listitem" key={artifact.metadataPath ?? artifact.artifactId}>
                  <ImageOutputCard
                    artifact={artifact}
                    imageCatalog={imageCatalog}
                    imageBusy={imageBusy}
                    onOpenExternalUrl={(url) => onOpenExternalUrl(url)}
                    onUseSameSettings={onUseSameImageSettings}
                    onVarySeed={(a) => onVaryImageSeed(a)}
                    onRevealPath={(path) => onRevealPath(path)}
                    onDelete={(id) => {
                      focusAfterDelete(index);
                      onDeleteImageArtifact(id);
                    }}
                    onNavigateSettings={() => onActiveTabChange("settings")}
                    menuExtra={[
                      ...(canUpscale(artifact)
                        ? [{
                            id: "upscale",
                            label: tStudio("imageUpscale.action", { defaultValue: "Upscale…" }),
                            onSelect: () => onUpscaleImage(artifact),
                            disabled: imageBusy,
                          }]
                        : []),
                      ...(send.menuItem(artifact.artifactId, item) ?? []),
                    ]}
                    footer={send.footer(artifact.artifactId, item)}
                  />
                </div>
              );
            })}
          </div>
        )}
        {end ? <div ref={end} aria-hidden="true" /> : null}
      </Panel>
    </div>
  );
}
