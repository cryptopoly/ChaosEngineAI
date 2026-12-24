import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { MediaLibraryCard } from "../../components/MediaLibraryCard";
import { ProjectChip, ProjectFilter, ProjectHeader } from "../../components/ProjectFilter";
import { PageHeaderActions } from "../../components/PageHeaderActions";
import { GalleryToolbar, type GalleryLayout } from "../../components/gallery/GalleryToolbar";
import { useGallerySend } from "../../components/gallery/useGallerySend";
import type { ActionMenuItem } from "../../components/ActionMenu";
import type { FilterChip } from "../../components/FilterChips";
import { Panel } from "../../components/Panel";
import { deleteLibraryItems, getLibrary, getLibraryAudio, getLibraryItem } from "../../api";
import type { TabId, VoiceEntryKind, VoiceLibraryKind, VoiceLibrarySummary } from "../../types";
import type { SendItem } from "../storyboard/sendToStoryboardLogic";
import { useSendToStoryboard, type UseSendToStoryboard } from "../storyboard/useSendToStoryboard";
import { ALL_PROJECTS, filterByProject, projectOptions, untaggedCount } from "../../utils/galleryProject";
import { openProjectAt } from "../storyboard/projectRoute";
import { formatClock } from "./audio";
import { exportTranscript, speakerNamer, type ExportFormat } from "./studio/transcript";
import { forgetTranscripts } from "./studio/transcriptSaves";
import { clearLibraryFilter, peekLibraryFilter, speechVoice } from "./libraryVoice";
import { appConfirmAction } from "../../utils/appConfirm";
import { formatImageTimestamp } from "../../utils";
import { saveFile } from "../../utils/saveFile";
import { useRefreshWhileOpen } from "../../hooks/useRefreshWhileOpen";

export interface VoiceLibraryTabProps {
  backendOnline: boolean;
  /** Open a transcript in Voice Studio's editor. */
  onOpenTranscript: (id: string) => void;
  /** Moves to another tab; used by Send to storyboard. */
  onTabChange?: (tab: TabId) => void;
  /** Open Speak with a saved clip's text and voice. */
  onSpeakAgain?: (request: { voice: string; text: string }) => void;
}

type Filter = "" | VoiceLibraryKind;

function safeName(title: string): string {
  return (title || "voice").replace(/[\\/:*?"<>|]+/g, "_").slice(0, 80);
}

export function LibraryCard({
  item,
  selected,
  onSelect,
  onOpen,
  onDelete,
  onSpeakAgain,
  storyboard,
}: {
  item: VoiceLibrarySummary;
  selected: boolean;
  onSelect: (on: boolean) => void;
  onOpen: () => void;
  onDelete: () => void;
  onSpeakAgain?: (request: { voice: string; text: string }) => void;
  storyboard: UseSendToStoryboard;
}) {
  const { t, i18n } = useTranslation("studio");
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const send = useGallerySend(storyboard);

  useEffect(
    () => () => {
      if (audioUrl) URL.revokeObjectURL(audioUrl);
    },
    [audioUrl],
  );

  const run = async (work: () => Promise<void>) => {
    setBusy(true);
    setError(null);
    try {
      await work();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const play = () => run(async () => setAudioUrl(URL.createObjectURL(await getLibraryAudio(item.id))));

  const exportTranscriptAs = (format: ExportFormat) =>
    run(async () => {
      const full = await getLibraryItem(item.id);
      const name = speakerNamer(full.speakers ?? {}, (n) => t("voice.editor.speaker", { defaultValue: "Speaker {n}", n: n + 1 }));
      const out = exportTranscript(format, full, full.segments, name);
      saveFile(new Blob([out.text], { type: out.type }), `${safeName(full.title)}.${format}`);
    });

  const exportAudio = (format: "" | "mp3") =>
    run(async () => {
      const blob = await getLibraryAudio(item.id, format);
      saveFile(blob, `${safeName(item.title)}${format ? ".mp3" : item.audio ?? ".wav"}`);
    });

  // The full text is read when needed: the list only carries the first 300 characters.
  const speakAgain = () =>
    run(async () => {
      const full = await getLibraryItem(item.id);
      onSpeakAgain?.({ voice: item.voice ?? "", text: full.text });
    });

  const voice = item.kind === "speech" ? speechVoice(item) : null;
  const kindLabel = (kind: string) =>
    kind === "clone"
      ? t("voice.voices.kindClone", { defaultValue: "Cloned" })
      : kind === "preset"
        ? t("voice.voices.kindPreset", { defaultValue: "Natural" })
        : kind === "design"
          ? t("voice.voices.kindDesign", { defaultValue: "Designed" })
          : t("voice.voices.kindBuiltin", { defaultValue: "Quick" });
  const cloned = item.kind === "speech" && (item.clonedVoice || voice?.kind === "clone");

  const meta = [
    voice?.name || null,
    // The galleries' date: short, no seconds (one formatter for the four libraries).
    formatImageTimestamp(new Date(item.createdAt * 1000).toISOString(), i18n.language),
    item.durationS != null ? formatClock(item.durationS) : null,
    item.speakerCount > 0 ? t("voice.library.speakers", { defaultValue: "{n} speakers", n: item.speakerCount }) : null,
  ].filter(Boolean);

  // Saved speech is the voice-over a film can use; the file path comes from the server when it is sent.
  const sendItem: SendItem | null =
    item.kind === "speech" && item.audio
      ? {
          kind: "voice",
          label: item.title,
          resolvePath: async () => {
            const path = (await getLibraryItem(item.id)).audioPath;
            if (!path) throw new Error(t("sendToStoryboard.noFile", { defaultValue: "This item has no file to send." }));
            return path;
          },
        }
      : null;

  // Export was a select on the card; its choices are menu items now.
  const exportLabel = (format: string) => t("voice.library.exportAs", { defaultValue: "Export {format}", format });
  const exports: ActionMenuItem[] = [
    ...(item.kind === "transcript"
      ? (["txt", "md", "srt", "vtt", "json"] as const).map((format) => ({
          id: `export-${format}`,
          label: exportLabel(format.toUpperCase()),
          disabled: busy,
          onSelect: () => void exportTranscriptAs(format),
        }))
      : []),
    ...(item.audio
      ? [
          {
            id: "export-audio",
            label: exportLabel(t("voice.library.originalAudio", { defaultValue: "Audio ({ext})", ext: item.audio.replace(".", "").toUpperCase() })),
            disabled: busy,
            onSelect: () => void exportAudio(""),
          },
        ]
      : []),
    ...(item.audio && item.audio !== ".mp3"
      ? [{ id: "export-mp3", label: exportLabel("MP3"), disabled: busy, onSelect: () => void exportAudio("mp3") }]
      : []),
  ];

  return (
    <MediaLibraryCard
      title={item.title}
      badge={item.kind === "transcript" ? t("voice.library.transcript", { defaultValue: "Transcript" }) : t("voice.library.speech", { defaultValue: "Speech" })}
      meta={meta.join(" · ")}
      chips={item.projectName ? <ProjectChip name={item.projectName} /> : undefined}
      preview={item.preview || undefined}
      selected={selected}
      onSelect={onSelect}
      selectLabel={t("voice.library.select", { defaultValue: "Select {title}", title: item.title })}
      tagsSlot={
        voice ? (
          <ul className="media-library-card__tags">
            <li className="badge subtle">{kindLabel(voice.kind)}</li>
            {cloned ? <li className="badge">{t("voice.library.aiMade", { defaultValue: "AI-made, cloned voice" })}</li> : null}
          </ul>
        ) : undefined
      }
      player={audioUrl ? <audio controls autoPlay src={audioUrl} /> : null}
      error={error}
      buttons={[
        ...(item.kind === "transcript"
          ? [{ id: "open", label: t("voice.queue.open", { defaultValue: "Open" }), onClick: onOpen }]
          : []),
        ...(item.kind === "speech" && onSpeakAgain
          ? [{ id: "speak-again", label: t("voice.library.speakAgain", { defaultValue: "Speak again" }), onClick: () => void speakAgain(), disabled: busy }]
          : []),
        ...(item.audio && !audioUrl
          ? [{ id: "play", label: t("voice.library.play", { defaultValue: "Play" }), onClick: () => void play(), disabled: busy }]
          : []),
      ]}
      menu={[
        ...exports,
        ...send.menuItem(item.id, sendItem),
        { id: "delete", label: t("voice.library.delete", { defaultValue: "Delete" }), danger: true, onSelect: onDelete },
      ]}
      menuLabel={busy ? t("voice.library.working", { defaultValue: "Working…" }) : t("voice.library.more", { defaultValue: "More actions" })}
      footer={send.footer(item.id, sendItem)}
    />
  );
}

/** The ticked items among those that are shown. */
export function selectedShown(shown: Array<{ id: string }>, selected: Set<string>): string[] {
  return shown.filter((item) => selected.has(item.id)).map((item) => item.id);
}

export function VoiceLibraryTab({ backendOnline, onOpenTranscript, onTabChange, onSpeakAgain }: VoiceLibraryTabProps) {
  const { t } = useTranslation("studio");
  const storyboard = useSendToStoryboard((tab) => onTabChange?.(tab));
  const [items, setItems] = useState<VoiceLibrarySummary[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [query, setQuery] = useState("");
  // Speak's "Saved to Library" link opens on Speech; read once here, then cleared.
  const [filter, setFilter] = useState<Filter>(peekLibraryFilter);
  useEffect(() => clearLibraryFilter(), []);
  const [projectFilter, setProjectFilter] = useState(ALL_PROJECTS);
  // Speech made with which kind of voice (D-73 L1); transcripts have no voice.
  const [voiceKind, setVoiceKind] = useState<"" | VoiceEntryKind>("");
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [error, setError] = useState<string | null>(null);
  const [layout, setLayout] = useState<GalleryLayout>("grid");
  const [sort, setSort] = useState<"newest" | "oldest">("newest");
  const request = useRef(0);

  const load = useCallback(async () => {
    const mine = ++request.current;
    try {
      const next = await getLibrary(query.trim(), filter, filter === "transcript" ? "" : voiceKind);
      if (mine !== request.current) return;
      setItems(next);
      setSelected((current) => new Set([...current].filter((id) => next.some((i) => i.id === id))));
      setError(null);
    } catch (err) {
      if (mine === request.current) setError(err instanceof Error ? err.message : String(err));
    } finally {
      if (mine === request.current) setLoaded(true);
    }
  }, [query, filter, voiceKind]);

  useEffect(() => {
    if (!backendOnline) return;
    const timer = window.setTimeout(() => void load(), 200);
    return () => window.clearTimeout(timer);
  }, [backendOnline, load]);
  // Speech an agent or the project lead made while this is open.
  useRefreshWhileOpen(backendOnline, load, { onOpen: false });

  const remove = async (ids: string[]) => {
    const message =
      ids.length === 1
        ? t("voice.library.confirmDelete", { defaultValue: "Delete this item and its audio? This cannot be undone." })
        : t("voice.library.confirmDeleteMany", { defaultValue: "Delete {n} items and their audio? This cannot be undone.", n: ids.length });
    if (!(await appConfirmAction(message, "delete"))) return;
    try {
      const deleted = new Set(await deleteLibraryItems(ids));
      forgetTranscripts([...deleted]); // Transcribe may still have one open
      setItems((all) => all.filter((i) => !deleted.has(i.id)));
      setSelected((current) => new Set([...current].filter((id) => !deleted.has(id))));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const projects = useMemo(() => projectOptions(items), [items]);
  const picked = projects.find((project) => project.id === projectFilter) ?? null;
  const shownItems = useMemo(() => {
    const kept = filterByProject(items, projectFilter);
    return [...kept].sort((a, b) => (sort === "oldest" ? a.createdAt - b.createdAt : b.createdAt - a.createdAt));
  }, [items, projectFilter, sort]);
  // Delete selected takes what can be seen; a tick on an item that a filter hides counts again when it is shown (SND-07).
  const chosen = selectedShown(shownItems, selected);

  const filters = useMemo(
    () =>
      [
        ["", t("voice.library.all", { defaultValue: "All" })],
        ["transcript", t("voice.library.transcripts", { defaultValue: "Transcripts" })],
        ["speech", t("voice.library.speechFilter", { defaultValue: "Speech" })],
      ] as const,
    [t],
  );

  const showLabel = t("voice.library.filter", { defaultValue: "Show" });
  const voiceLabel = t("voice.library.voiceKind", { defaultValue: "Voice" });
  const voiceKinds: Array<["" | VoiceEntryKind, string]> = [
    ["", t("voice.library.anyVoice", { defaultValue: "Any voice" })],
    ["preset", t("voice.voices.kindPreset", { defaultValue: "Natural" })],
    ["builtin", t("voice.voices.kindBuiltin", { defaultValue: "Quick" })],
    ["clone", t("voice.voices.kindClone", { defaultValue: "Cloned" })],
    ["design", t("voice.voices.kindDesign", { defaultValue: "Designed" })],
  ];
  const chips: FilterChip[] = [];
  if (filter) {
    chips.push({ id: "kind", label: `${showLabel}: ${filters.find(([value]) => value === filter)?.[1] ?? filter}`, onRemove: () => setFilter("") });
  }
  if (voiceKind && filter !== "transcript") {
    chips.push({ id: "voice", label: `${voiceLabel}: ${voiceKinds.find(([value]) => value === voiceKind)?.[1] ?? voiceKind}`, onRemove: () => setVoiceKind("") });
  }
  if (projectFilter !== ALL_PROJECTS) {
    chips.push({
      id: "project",
      label: `${t("galleryProject.filter", { defaultValue: "Project" })}: ${picked?.name ?? t("galleryProject.none", { defaultValue: "No project" })}`,
      onRemove: () => setProjectFilter(ALL_PROJECTS),
    });
  }

  return (
    <div className="content-grid discover-page voice-page">
      {onTabChange ? (
        <PageHeaderActions>
          <button type="button" className="secondary-button" onClick={() => onTabChange("voice-studio")}>
            {t("voice.library.openStudio", { defaultValue: "Open Studio" })}
          </button>
          <button type="button" className="secondary-button" onClick={() => onTabChange("voice-models")}>
            {t("studioKit.models", { defaultValue: "Models" })}
          </button>
        </PageHeaderActions>
      ) : null}
      <Panel
        subtitle={t("voice.library.subtitle", { defaultValue: "Transcripts and speech you have made, kept on this computer" })}
        className="span-2 gallery-page"
      >
        {!backendOnline ? (
          <div className="empty-state">
            <p className="muted-text">{t("voice.offline", { defaultValue: "Waiting for the backend…" })}</p>
          </div>
        ) : (
          <div className="voice-studio">
            <GalleryToolbar
              search={{ value: query, onChange: setQuery, placeholder: t("voice.library.search", { defaultValue: "Search titles and text" }) }}
              filters={
                <>
                  <div className="gallery-toolbar__field">
                    <span id="voice-library-kind">{showLabel}</span>
                    <div className="segmented" role="radiogroup" aria-labelledby="voice-library-kind">
                      {filters.map(([value, label]) => (
                        <button
                          key={value || "all"}
                          type="button"
                          role="radio"
                          aria-checked={filter === value}
                          className={filter === value ? "segment active" : "segment"}
                          onClick={() => setFilter(value)}
                        >
                          {label}
                        </button>
                      ))}
                    </div>
                  </div>
                  <label>
                    {voiceLabel}
                    <select
                      className="text-input voice-library__voice-kind"
                      value={voiceKind}
                      disabled={filter === "transcript"}
                      onChange={(e) => setVoiceKind(e.target.value as "" | VoiceEntryKind)}
                    >
                      {voiceKinds.map(([value, label]) => (
                        <option key={value || "any"} value={value}>
                          {label}
                        </option>
                      ))}
                    </select>
                  </label>
                  <ProjectFilter
                    options={projects}
                    value={projectFilter}
                    onChange={setProjectFilter}
                    untagged={untaggedCount(items)}
                    total={items.length}
                  />
                </>
              }
              chips={chips}
              onClearFilters={() => {
                setFilter("");
                setVoiceKind("");
                setProjectFilter(ALL_PROJECTS);
              }}
              sort={{
                value: sort,
                onChange: (value) => setSort(value as "newest" | "oldest"),
                options: [
                  { value: "newest", label: t("voice.library.sortNewest", { defaultValue: "Newest first" }) },
                  { value: "oldest", label: t("voice.library.sortOldest", { defaultValue: "Oldest first" }) },
                ],
              }}
              layout={layout}
              onLayoutChange={setLayout}
              extra={
                chosen.length > 0 ? (
                  <button type="button" className="secondary-button danger-button" onClick={() => void remove(chosen)}>
                    {t("voice.library.deleteSelected", { defaultValue: "Delete selected ({n})", n: chosen.length })}
                  </button>
                ) : null
              }
            />
            {error ? (
              <p className="voice-error" role="alert">
                {error}
              </p>
            ) : null}
            {picked ? (
              <ProjectHeader
                name={picked.name}
                counts={{
                  speech: shownItems.filter((item) => item.kind === "speech").length,
                  transcripts: shownItems.filter((item) => item.kind === "transcript").length,
                }}
                onOpen={
                  storyboard.enabled
                    ? () => {
                        openProjectAt(picked.id, "pictures");
                        onTabChange?.("storyboard");
                      }
                    : undefined
                }
              />
            ) : null}
            {!loaded ? (
              <p className="muted-text">{t("voice.library.loading", { defaultValue: "Loading…" })}</p>
            ) : shownItems.length === 0 ? (
              <div className="empty-state">
                <p className="muted-text">
                  {query || filter || voiceKind || projectFilter !== ALL_PROJECTS
                    ? t("voice.library.noMatch", { defaultValue: "Nothing matches." })
                    : t("voice.library.emptyAuto", { defaultValue: "Nothing here yet. Transcripts and speech made in Voice Studio are kept here." })}
                </p>
              </div>
            ) : (
              <div className={`gallery-grid voice-library__grid${layout === "list" ? " gallery-grid--list" : ""}`} role="list">
                {shownItems.map((item) => (
                  <div role="listitem" key={item.id}>
                  <LibraryCard
                    item={item}
                    selected={selected.has(item.id)}
                    onSelect={(on) =>
                      setSelected((current) => {
                        const next = new Set(current);
                        if (on) next.add(item.id);
                        else next.delete(item.id);
                        return next;
                      })
                    }
                    onOpen={() => onOpenTranscript(item.id)}
                    onDelete={() => void remove([item.id])}
                    onSpeakAgain={onSpeakAgain}
                    storyboard={storyboard}
                  />
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </Panel>
    </div>
  );
}
