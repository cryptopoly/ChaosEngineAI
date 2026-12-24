/**
 * Music > Library: every track the Studio made, as cards (or rows) with a player, an inline rename, tags,
 * the style prompt, Send to storyboard, "Make another like this" and delete. Filter by text and tag, sort by
 * newest, oldest or longest. Cards are draggable (`application/x-chaos-media`); the keyboard path is the
 * Send to storyboard menu.
 */
import { useMemo, useState, type DragEvent } from "react";
import { useTranslation } from "react-i18next";
import type { TabRequest } from "../../constants";
import { AudioPlayer } from "../../components/AudioPlayer";
import { CloseIcon, PlayIcon, PlusIcon } from "../../components/icons/ActionIcons";
import { WaveformCanvas } from "../../components/WaveformCanvas";
import { formatClock } from "../voice/audio";
import { MediaLibraryCard } from "../../components/MediaLibraryCard";
import { Panel } from "../../components/Panel";
import { ProjectChip, ProjectFilter, ProjectHeader } from "../../components/ProjectFilter";
import { PageHeaderActions } from "../../components/PageHeaderActions";
import { GalleryToolbar, type GalleryLayout } from "../../components/gallery/GalleryToolbar";
import { useGallerySend } from "../../components/gallery/useGallerySend";
import { useGrowingList } from "../../components/gallery/useGrowingList";
import type { FilterChip } from "../../components/FilterChips";
import type { UseMusicState } from "../../hooks/useMusicState";
import { useRefreshWhileOpen } from "../../hooks/useRefreshWhileOpen";
import { formatImageTimestamp } from "../../utils";
import type { MusicLibraryItem } from "../../types";
import { ALL_PROJECTS, projectOptions, untaggedCount } from "../../utils/galleryProject";
import { ConfirmDialog } from "../storyboard/ConfirmDialog";
import { openProjectAt } from "../storyboard/projectRoute";
import { useSendToStoryboard } from "../storyboard/useSendToStoryboard";
import {
  DEFAULT_LIBRARY_FILTER,
  allTags,
  clock,
  diskLabel,
  filterLibrary,
  itemFilePath,
  itemRevealPath,
  libraryCounts,
  megabytes,
  withTag,
  type LibraryFilter,
  type LibraryKind,
  type LibrarySort,
} from "./musicLogic";
import { LicenceAttribution } from "./aceMusic";
import { UnsavedTracks } from "./UnsavedTracks";
import { useTrackAudio } from "./useTrackAudio";

export interface MusicLibraryTabProps {
  music: UseMusicState;
  backendOnline: boolean;
  onTabChange: (request: TabRequest) => void;
  /** Opens the attribution link shown while the library holds a track of a model whose licence asks for one. */
  onOpenExternalUrl?: (url: string) => void;
  /** Shows a track's file in the file manager (the Reveal File button). */
  onRevealPath?: (path: string) => void;
}

/**
 * A card fetches and decodes its audio only when the user shows interest (hover, focus or a press), not when it
 * scrolls into view, so a long library opens without reading every file. Until then it shows a play button: one
 * press loads the file and starts playing.
 */
export function LibraryPlayer({ item }: { item: MusicLibraryItem }) {
  const { t } = useTranslation("studio");
  const [engaged, setEngaged] = useState(false);
  const [pressed, setPressed] = useState(false);
  const audio = useTrackAudio(item.id, item.durationS ?? 0, engaged);
  const engage = () => setEngaged(true);
  const seconds = item.durationS ?? 0;
  return (
    <div className="music-library__player" onPointerEnter={engage} onFocusCapture={engage}>
      {audio.url ? (
        <AudioPlayer src={audio.url} durationS={seconds} peaks={audio.peaks} label={item.title} autoPlay={pressed} />
      ) : audio.failed ? (
        <p className="muted-text">{t("musicStudio.result.audioFailed", { defaultValue: "The audio file could not be loaded." })}</p>
      ) : (
        <div className="audio-player music-library__idle-player">
          <div className="audio-player__controls">
            <button
              type="button"
              className="secondary-button audio-player__button"
              aria-label={t("musicStudio.result.play", { defaultValue: "Play {title}, {seconds} seconds", title: item.title, seconds: Math.round(seconds) })}
              aria-busy={pressed || undefined}
              disabled={pressed}
              onClick={() => {
                setPressed(true);
                engage();
              }}
            >
              <PlayIcon />
            </button>
          </div>
          <div className="audio-player__wave">
            <WaveformCanvas peaks={NO_PEAKS} progress={0} />
          </div>
          <span className="audio-player__time">
            {pressed ? t("musicStudio.result.audioLoading", { defaultValue: "Loading the audio…" }) : `${formatClock(0)} / ${formatClock(seconds)}`}
          </span>
        </div>
      )}
    </div>
  );
}

const NO_PEAKS: number[] = [];

function TagEditor({ item, onChange }: { item: MusicLibraryItem; onChange: (tags: string[]) => void }) {
  const { t } = useTranslation("studio");
  const [adding, setAdding] = useState(false);
  const [draft, setDraft] = useState("");
  function commit() {
    const next = withTag(item.tags, draft);
    setDraft("");
    setAdding(false);
    if (next !== item.tags) onChange(next);
  }
  return (
    <ul className="media-library-card__tags music-library__tags">
      {item.tags.map((tag) => (
        <li key={tag} className="badge subtle music-library__tag">
          {tag}
          <button
            type="button"
            className="music-library__tag-remove"
            aria-label={t("musicLibrary.removeTag", { defaultValue: "Remove tag {tag}", tag })}
            onClick={() => onChange(item.tags.filter((entry) => entry !== tag))}
          >
            <CloseIcon />
          </button>
        </li>
      ))}
      <li>
        {adding ? (
          <input
            className="text-input music-library__tag-input"
            autoFocus
            maxLength={40}
            value={draft}
            aria-label={t("musicLibrary.addTag", { defaultValue: "Add tag" })}
            onChange={(event) => setDraft(event.target.value)}
            onBlur={commit}
            onKeyDown={(event) => {
              if (event.key === "Enter") commit();
              if (event.key === "Escape") {
                setDraft("");
                setAdding(false);
              }
            }}
          />
        ) : (
          <button type="button" className="secondary-button music-library__add-tag" onClick={() => setAdding(true)}>
            <PlusIcon /> {t("musicLibrary.addTag", { defaultValue: "Add tag" })}
          </button>
        )}
      </li>
    </ul>
  );
}

function RenameField({ item, onRename, onDone }: { item: MusicLibraryItem; onRename: (title: string) => void; onDone: () => void }) {
  const { t } = useTranslation("studio");
  const [draft, setDraft] = useState(item.title);
  function commit() {
    const next = draft.trim();
    onDone();
    if (next && next !== item.title) onRename(next);
  }
  return (
    <input
      className="text-input music-library__rename"
      autoFocus
      maxLength={200}
      value={draft}
      aria-label={t("musicLibrary.rename", { defaultValue: "Rename" })}
      onChange={(event) => setDraft(event.target.value)}
      onBlur={commit}
      onKeyDown={(event) => {
        if (event.key === "Enter") commit();
        if (event.key === "Escape") onDone();
      }}
    />
  );
}

export function MusicLibraryTab({ music, backendOnline, onTabChange, onOpenExternalUrl, onRevealPath }: MusicLibraryTabProps) {
  const { t, i18n } = useTranslation("studio");
  const { library, runtime } = music;
  const storyboard = useSendToStoryboard((tab) => onTabChange(tab));
  const [filter, setFilter] = useState<LibraryFilter>(DEFAULT_LIBRARY_FILTER);
  const send = useGallerySend(storyboard);
  const [layout, setLayout] = useState<GalleryLayout>("grid");
  const [selected, setSelected] = useState<Set<string>>(() => new Set());
  const [renaming, setRenaming] = useState<string | null>(null);
  const [pendingDelete, setPendingDelete] = useState<string[] | null>(null);

  // Opening the Library shows what the backend has now (a track made in another window, a delete).
  const { refreshLibrary } = library;
  // It also follows the jobs that finish while it is open (a song the project lead made).
  useRefreshWhileOpen(backendOnline, refreshLibrary);

  const items = useMemo(() => filterLibrary(library.items, filter), [library.items, filter]);
  const { shown, end } = useGrowingList(items);
  const tags = useMemo(() => allTags(library.items), [library.items]);
  const counts = libraryCounts(library.items);
  const kind: LibraryKind = filter.kind ?? "all";
  const projects = useMemo(() => projectOptions(library.items), [library.items]);
  const picked = projects.find((project) => project.id === filter.project) ?? null;
  const pickedItems = picked ? library.items.filter((item) => item.projectId === picked.id) : [];

  // "Delete selected" takes the ticked items that are shown: a search, a tag, a project or a kind may hide some (SND-07).
  const chosen = items.filter((item) => selected.has(item.id)).map((item) => item.id);

  function chooseKind(next: LibraryKind) {
    setFilter({ ...filter, kind: next });
  }

  function toggle(id: string, on: boolean) {
    setSelected((previous) => {
      const next = new Set(previous);
      if (on) next.add(id);
      else next.delete(id);
      return next;
    });
  }

  async function confirmDelete() {
    const ids = pendingDelete ?? [];
    setPendingDelete(null);
    const deleted = await library.deleteItems(ids);
    setSelected((previous) => new Set([...previous].filter((id) => !deleted.includes(id))));
    music.studio.forgetResults(deleted);
  }

  function onDragStart(event: DragEvent<HTMLElement>, item: MusicLibraryItem) {
    event.dataTransfer.setData("application/x-chaos-media", JSON.stringify({ kind: item.kind === "sound" ? "sfx" : "music", id: item.id }));
    event.dataTransfer.effectAllowed = "copy";
  }

  const subtitle = t("musicLibrary.subtitle", {
    defaultValue: "{tracks, plural, one {# track} other {# tracks}} · {sounds, plural, one {# sound} other {# sounds}} · {size} on disk",
    tracks: counts.tracks,
    sounds: counts.sounds,
    size: diskLabel(library.diskBytes),
  });

  let body;
  if (!backendOnline) {
    body = (
      <div className="empty-state">
        <p className="muted-text">{t("musicStudio.offline", { defaultValue: "Waiting for the backend…" })}</p>
      </div>
    );
  } else if (!library.loaded) {
    body = (
      <div className="empty-state">
        <p className="muted-text">{t("musicLibrary.loading", { defaultValue: "Loading your library…" })}</p>
      </div>
    );
  } else if (library.items.length === 0) {
    body = (
      <div className="empty-state">
        <p className="muted-text">{t("musicLibrary.empty", { defaultValue: "No music yet. Describe a track and press Make track." })}</p>
        <button type="button" className="primary-button" onClick={() => onTabChange("music-studio")}>
          {t("musicLibrary.openStudio", { defaultValue: "Open Studio" })}
        </button>
      </div>
    );
  } else if (items.length === 0 && kind !== "all" && (kind === "sound" ? counts.sounds : counts.tracks) === 0) {
    body = (
      <div className="empty-state">
        <p className="muted-text">
          {kind === "sound"
            ? t("musicLibrary.emptySounds", { defaultValue: "No sound effects yet. In the Studio, switch to Sounds and describe one." })
            : t("musicLibrary.emptyTracks", { defaultValue: "No music tracks yet. Describe a track in the Studio and press Make track." })}
        </p>
        <button type="button" className="primary-button" onClick={() => onTabChange("music-studio")}>
          {t("musicLibrary.openStudio", { defaultValue: "Open Studio" })}
        </button>
      </div>
    );
  } else if (items.length === 0) {
    body = (
      <div className="empty-state">
        <p className="muted-text">{t("musicLibrary.noMatch", { defaultValue: "Nothing matches." })}</p>
        <button type="button" className="secondary-button" onClick={() => setFilter(DEFAULT_LIBRARY_FILTER)}>
          {t("musicLibrary.clearFilters", { defaultValue: "Clear filters" })}
        </button>
      </div>
    );
  } else {
    body = (
      <div className={`gallery-grid music-library__grid${layout === "list" ? " gallery-grid--list" : ""}`} role="list">
        {shown.map((item) => {
          const sendItem = {
            kind: item.kind === "sound" ? ("sfx" as const) : ("music" as const),
            path: itemFilePath(runtime?.libraryDir, item),
            label: item.title,
            seconds: item.durationS ?? null,
          };
          const revealPath = itemRevealPath(runtime?.libraryDir, item);
          const size = megabytes(item.sizeBytes);
          // The galleries' date: short, no seconds (one formatter for the four libraries).
          const date = formatImageTimestamp(new Date(item.createdAt * 1000).toISOString(), i18n.language);
          const meta = [clock(item.durationS), item.modelName, size, date, item.seed != null ? t("musicStudio.result.seed", { defaultValue: "seed {seed}", seed: item.seed }) : null]
            .filter(Boolean)
            .join(" · ");
          return (
            <div role="listitem" key={item.id} className="music-library__item">
              <MediaLibraryCard
                title={
                  renaming === item.id ? (
                    <RenameField item={item} onRename={(title) => void library.renameItem(item.id, title)} onDone={() => setRenaming(null)} />
                  ) : (
                    item.title
                  )
                }
                badge={item.kind === "sound" ? t("musicLibrary.kind.sound", { defaultValue: "Sound" }) : t("musicLibrary.kind.track", { defaultValue: "Track" })}
                meta={meta}
                chips={item.projectName ? <ProjectChip name={item.projectName} /> : undefined}
                preview={item.caption}
                selected={selected.has(item.id)}
                onSelect={(on) => toggle(item.id, on)}
                selectLabel={t("musicLibrary.select", { defaultValue: "Select {title}", title: item.title })}
                tagsSlot={<TagEditor item={item} onChange={(next) => void library.setTags(item.id, next)} />}
                player={<LibraryPlayer item={item} />}
                draggable
                onDragStart={(event) => onDragStart(event, item)}
                buttons={[
                  {
                    id: "make-another",
                    label: t("musicLibrary.makeAnother", { defaultValue: "Make another like this" }),
                    onClick: () => music.makeAnotherLike(item),
                  },
                  { id: "rename", label: t("musicLibrary.rename", { defaultValue: "Rename" }), onClick: () => setRenaming(item.id) },
                  ...(onRevealPath && revealPath
                    ? [{ id: "reveal", label: t("musicLibrary.revealFile", { defaultValue: "Reveal file" }), onClick: () => onRevealPath(revealPath) }]
                    : []),
                ]}
                menu={[
                  ...send.menuItem(item.id, sendItem),
                  {
                    id: "delete",
                    label: t("musicLibrary.delete", { defaultValue: "Delete" }),
                    danger: true,
                    onSelect: () => setPendingDelete([item.id]),
                  },
                ]}
                menuLabel={t("musicLibrary.more", { defaultValue: "More actions" })}
                footer={send.footer(item.id, sendItem)}
              />
            </div>
          );
        })}
      </div>
    );
  }

  const kindLabels: Record<LibraryKind, string> = {
    all: t("musicLibrary.kindFilter.all", { defaultValue: "All ({n})", n: library.items.length }),
    track: t("musicLibrary.kindFilter.music", { defaultValue: "Music ({n})", n: counts.tracks }),
    sound: t("musicLibrary.kindFilter.sounds", { defaultValue: "Sound effects ({n})", n: counts.sounds }),
  };
  const showLabel = t("musicLibrary.kindFilter.label", { defaultValue: "Show" });
  const tagLabel = t("musicLibrary.filter.tag", { defaultValue: "Tag" });
  const projectValue = filter.project ?? ALL_PROJECTS;
  // A model whose licence asks for its link on every screen that plays its music (ACE Music).
  const attributed = music.variants?.find((variant) => variant.licence?.attributionUrl && library.items.some((item) => item.model === variant.id));
  const chips: FilterChip[] = [];
  if (kind !== "all") chips.push({ id: "kind", label: `${showLabel}: ${kindLabels[kind]}`, onRemove: () => chooseKind("all") });
  if (filter.tag) chips.push({ id: "tag", label: `${tagLabel}: ${filter.tag}`, onRemove: () => setFilter({ ...filter, tag: "" }) });
  if (projectValue !== ALL_PROJECTS) {
    chips.push({
      id: "project",
      label: `${t("galleryProject.filter", { defaultValue: "Project" })}: ${picked?.name ?? t("galleryProject.none", { defaultValue: "No project" })}`,
      onRemove: () => setFilter({ ...filter, project: ALL_PROJECTS }),
    });
  }

  const toolbar =
    backendOnline && library.items.length > 0 ? (
      <GalleryToolbar
        search={{
          value: filter.query,
          onChange: (query) => setFilter({ ...filter, query }),
          placeholder: t("musicLibrary.search", { defaultValue: "Search titles, prompts, tags" }),
        }}
        filters={
          <>
            <div className="gallery-toolbar__field">
              <span id="music-library-kind">{showLabel}</span>
              <div className="segmented music-library__kinds" role="group" aria-labelledby="music-library-kind">
                {(["all", "track", "sound"] as const).map((value) => (
                  <button key={value} type="button" className={`segment${kind === value ? " active" : ""}`} aria-pressed={kind === value} onClick={() => chooseKind(value)}>
                    {kindLabels[value]}
                  </button>
                ))}
              </div>
            </div>
            <label>
              {tagLabel}
              <select
                className="text-input music-library__select"
                value={filter.tag}
                onChange={(event) => setFilter({ ...filter, tag: event.target.value })}
              >
                <option value="">{t("musicLibrary.filter.anyTag", { defaultValue: "Any tag" })}</option>
                {tags.map((tag) => (
                  <option key={tag} value={tag}>
                    {tag}
                  </option>
                ))}
              </select>
            </label>
            <ProjectFilter
              options={projects}
              value={projectValue}
              onChange={(project) => setFilter({ ...filter, project })}
              untagged={untaggedCount(library.items)}
              total={library.items.length}
            />
          </>
        }
        chips={chips}
        onClearFilters={() => setFilter({ ...DEFAULT_LIBRARY_FILTER, query: filter.query, sort: filter.sort })}
        sort={{
          value: filter.sort,
          onChange: (value) => setFilter({ ...filter, sort: value as LibrarySort }),
          options: [
            { value: "newest", label: t("musicLibrary.sort.newest", { defaultValue: "Newest first" }) },
            { value: "oldest", label: t("musicLibrary.sort.oldest", { defaultValue: "Oldest first" }) },
            { value: "longest", label: t("musicLibrary.sort.longest", { defaultValue: "Longest first" }) },
          ],
        }}
        layout={layout}
        onLayoutChange={setLayout}
        extra={
          <>
            <LicenceAttribution licence={attributed?.licence} onOpenExternalUrl={onOpenExternalUrl} />
            {chosen.length > 0 ? (
              <button type="button" className="secondary-button danger-button" onClick={() => setPendingDelete(chosen)}>
                {t("musicLibrary.deleteSelected", { defaultValue: "Delete selected ({n})", n: chosen.length })}
              </button>
            ) : null}
          </>
        }
      />
    ) : null;

  return (
    <div className="content-grid music-page">
      <Panel
        subtitle={subtitle}
        className="span-2 music-library panel-scroll gallery-page"
      >
        <PageHeaderActions>
          <button type="button" className="secondary-button" onClick={() => onTabChange("music-studio")}>
            {t("musicLibrary.openStudio", { defaultValue: "Open Studio" })}
          </button>
          <button type="button" className="secondary-button" onClick={() => onTabChange("music-models")}>
            {t("studioKit.models", { defaultValue: "Models" })}
          </button>
        </PageHeaderActions>
        {backendOnline ? <UnsavedTracks library={library} /> : null}
        {toolbar}
        {picked ? (
          <ProjectHeader
            name={picked.name}
            counts={{
              tracks: pickedItems.filter((item) => item.kind !== "sound").length,
              sounds: pickedItems.filter((item) => item.kind === "sound").length,
            }}
            onOpen={
              storyboard.enabled
                ? () => {
                    openProjectAt(picked.id, "pictures");
                    onTabChange("storyboard");
                  }
                : undefined
            }
          />
        ) : null}
        {body}
        {end ? <div ref={end} aria-hidden="true" /> : null}
      </Panel>
      {pendingDelete ? (
        <ConfirmDialog
          title={t("musicLibrary.delete", { defaultValue: "Delete" })}
          body={
            <p>
              {pendingDelete.length === 1
                ? t("musicLibrary.confirmDelete", { defaultValue: "Delete this item and its audio? This cannot be undone." })
                : t("musicLibrary.confirmDeleteMany", { defaultValue: "Delete {n} items and their audio? This cannot be undone.", n: pendingDelete.length })}
            </p>
          }
          confirmLabel={t("musicLibrary.delete", { defaultValue: "Delete" })}
          danger
          onConfirm={() => void confirmDelete()}
          onCancel={() => setPendingDelete(null)}
        />
      ) : null}
    </div>
  );
}
