/**
 * Music and Audio > Models: every music model, installed or not, on the shared Models shell (`ModelsPage`) through the
 * music adapter. Above the list: the callout for a machine that cannot run music yet, the music pack install
 * banner (only while the pack is missing or installing) and the first-run line. Row detail carries the
 * measured speed, the licence lines and the model card link; the licence chip opens the licence screen.
 */
import { ModelStatusPill } from "../../components/models/ModelStatusChip";
import { useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { useHubStatsItems } from "../../hooks/useHubStatsItems";
import { LicenceChip, type ModelLicence } from "../../components/LicenceChip";
import { LicenceScreen } from "../../components/LicenceScreen";
import { recommendedFor } from "../../components/studio/adviceText";
import { MakesChips } from "../../components/MakesChips";
import {
  MODELS_ROW_GRID,
  ModelCard,
  ModelDetailList,
  ModelDownloadControls,
  ModelMemoryCell,
  ModelsPage,
  confirmAndDelete,
  confirmAndDeleteDownload,
  fitLabel,
  fitSortRank,
  resolveModelStatus,
  statusSortRank,
  type ModelAvailabilityFilter,
  type ModelFilterGroup,
  type ModelRow,
  type ModelSortOption,
  type ModelsPageColumn,
  type SortDir,
} from "../../components/models";
import { buildMusicEntries, measuredSpeed, musicEntryMatchesQuery, type MusicModelEntry } from "../../components/models/adapters/music";
import type { TFn } from "./musicLogic";
import type { UseMusicState } from "../../hooks/useMusicState";
import { AceMusicPackNotice, LicenceAttribution } from "./aceMusic";
import { MusicListsFailed, useMusicLists } from "./musicLists";
import { MusicPackBanner } from "./MusicPackBanner";
import { SoundPackNotice } from "./SoundPackNotice";
import { isLicenceAccepted, rememberLicenceAccepted } from "./musicLicence";
import { unsupportedBadge, unsupportedText } from "./musicUnsupported";
import { useFilmReturn } from "../storyboard/filmReturn";

export interface MusicModelsPageProps {
  music: UseMusicState;
  backendOnline: boolean;
  availability: ModelAvailabilityFilter;
  onAvailabilityChange: (value: ModelAvailabilityFilter) => void;
  onOpenExternalUrl: (url: string) => void;
}

/** The platform chips a row shows: only the lanes this computer has (B1382). A Mac names Apple Silicon,
 * an NVIDIA PC names CUDA; where neither lane runs every platform is listed, since that is the answer
 * to "what would I need". */
export function platformsForHost(platforms: readonly string[], lane: string | null | undefined): string[] {
  const own = lane === "mlx" ? "apple-silicon" : lane === "cuda" ? "cuda" : null;
  if (!own) return [...platforms];
  return platforms.filter((platform) => platform === own || platform === "cpu");
}

/** The music model the film that opened this page picked, while it is not installed here. */
export function filmMusicPick(
  fromFilm: { tab: string; pick?: string } | null,
  entries: readonly MusicModelEntry[],
): MusicModelEntry | null {
  if (fromFilm?.tab !== "music-models" || !fromFilm.pick) return null;
  const entry = entries.find((row) => row.id === fromFilm.pick && row.source.kind !== "sound");
  return entry && !entry.availableLocally ? entry : null;
}

export function musicSortOptions(t: (key: string, options?: Record<string, unknown>) => string): ModelSortOption<MusicModelEntry>[] {
  return [
    {
      id: "fit",
      label: t("musicModels.sort.fit", { defaultValue: "Best fit first" }),
      defaultDir: "asc",
      summary: () => t("musicModels.sort.fitSummary", { defaultValue: "best fit first" }),
      compare: (a, b) =>
        Number(Boolean(b.entry.bestFit)) - Number(Boolean(a.entry.bestFit)) || fitSortRank(a.entry.fit) - fitSortRank(b.entry.fit),
    },
    {
      id: "size",
      label: t("musicModels.sort.size", { defaultValue: "Size" }),
      defaultDir: "asc",
      summary: (dir) =>
        dir === "asc"
          ? t("musicModels.sort.smallestFirst", { defaultValue: "smallest first" })
          : t("musicModels.sort.largestFirst", { defaultValue: "largest first" }),
      value: (row) => row.entry.sizeGb,
    },
    {
      id: "name",
      label: t("musicModels.sort.name", { defaultValue: "Name" }),
      defaultDir: "asc",
      summary: () => t("musicModels.sort.nameSummary", { defaultValue: "name A-Z" }),
      compare: (a, b) => a.entry.name.localeCompare(b.entry.name),
    },
    {
      id: "status",
      label: t("musicModels.sort.status", { defaultValue: "Status" }),
      defaultDir: "asc",
      summary: () => t("musicModels.sort.statusSummary", { defaultValue: "installed first" }),
      compare: (a, b) => statusSortRank(a.status) - statusSortRank(b.status),
    },
  ];
}

export function MusicModelsPage({ music, backendOnline, availability, onAvailabilityChange, onOpenExternalUrl }: MusicModelsPageProps) {
  const { t } = useTranslation("studio");
  const { t: tLibrary } = useTranslation("library");
  const hubStatsItems = useHubStatsItems();
  const [search, setSearch] = useState("");
  const [makesFilter, setMakesFilter] = useState("all");
  const [licenceFilter, setLicenceFilter] = useState("all");
  const [sortId, setSortId] = useState("fit");
  const [sortDir, setSortDir] = useState<SortDir>("asc");
  const [expanded, setExpanded] = useState<Set<string>>(() => new Set());
  const [licenceFor, setLicenceFor] = useState<MusicModelEntry | null>(null);
  const [acceptedTick, setAcceptedTick] = useState(0);

  const { runtime, families, downloads } = music;
  const lists = useMusicLists(music.catalogLoaded, backendOnline, music.refreshMusicData);
  const fromFilm = useFilmReturn();
  const unavailable = runtime?.unavailableReason ?? null;
  const unavailableText = unavailable ? unsupportedText(t as unknown as TFn, unavailable, runtime?.unavailableCode) : "";
  const entries = useMemo(
    () => buildMusicEntries(families, { loadedEngineModel: runtime?.loadedModel ?? runtime?.acemusic?.loadedModel ?? null }),
    [families, runtime?.loadedModel, runtime?.acemusic?.loadedModel],
  );
  const sortOptions = useMemo(() => musicSortOptions(t), [t]);
  const tf = t as unknown as (key: string, options?: Record<string, unknown>) => string;

  const groups: ModelFilterGroup<MusicModelEntry>[] = [
    {
      id: "makes",
      label: t("musicModels.filter.makes", { defaultValue: "Makes" }),
      kind: "select",
      value: makesFilter,
      defaultValue: "all",
      options: [
        { value: "all", label: t("musicModels.filter.makesAll", { defaultValue: "Everything" }) },
        { value: "songs", label: t("models.makes.songs", { defaultValue: "Songs with vocals" }) },
        { value: "instrumental", label: t("models.makes.instrumental", { defaultValue: "Instrumental" }) },
        { value: "sfx", label: t("models.makes.sfx", { defaultValue: "Sound effects" }) },
      ],
      onChange: setMakesFilter,
      predicate: (entry, value) => entry.source.makes.includes(value as never),
    },
    {
      id: "licence",
      label: t("musicModels.filter.licence", { defaultValue: "Licence" }),
      kind: "select",
      value: licenceFilter,
      defaultValue: "all",
      options: [
        { value: "all", label: t("musicModels.filter.licenceAny", { defaultValue: "Any licence" }) },
        { value: "commercial", label: t("musicModels.filter.commercialOnly", { defaultValue: "Commercial use ok" }) },
      ],
      onChange: setLicenceFilter,
      predicate: (entry) => entry.source.licence?.commercial === "yes",
    },
  ];

  const columns: ModelsPageColumn[] = [
    { id: "model", label: t("musicModels.column.model", { defaultValue: "Model" }), sortId: "name" },
    // What it makes is the row's one line under the name; the licence is in the expanded row.
    { id: "licence", label: t("musicModels.column.licence", { defaultValue: "Licence" }), detail: true },
    { id: "size", label: t("musicModels.column.size", { defaultValue: "Size" }), sortId: "size" },
    { id: "fit", label: t("musicModels.column.fit", { defaultValue: "Fit" }), sortId: "fit" },
    { id: "status", label: t("musicModels.column.status", { defaultValue: "Status" }), sortId: "status" },
  ];

  function toggleExpanded(id: string) {
    setExpanded((previous) => {
      const next = new Set(previous);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }

  function licenceOf(entry: MusicModelEntry): ModelLicence | null {
    const licence = entry.source.licence;
    if (!licence) return null;
    return { ...licence, summary: licence.summaryLines?.[0] ?? licence.name };
  }

  function renderRow({ entry, status }: ModelRow<MusicModelEntry>) {
    const variant = entry.source;
    // A sound row follows the sounds lane, which may be missing where music runs (an NVIDIA GPU).
    // ACE Music has its own program, which may not be published for a computer that runs the other music models.
    const ownPack = variant.kind === "sound" ? runtime?.sound : variant.pack === "acemusic" ? runtime?.acemusic : undefined;
    const ownBlock = ownPack?.unavailableReason ?? null;
    const rowUnavailable = ownBlock ?? unavailable;
    const rowUnavailableText = ownBlock
      ? unsupportedText(tf as unknown as TFn, ownBlock, ownPack?.unavailableCode)
      : unavailableText;
    const licence = licenceOf(entry);
    const needsLicence = Boolean(licence?.gated || licence?.acceptInApp) && !isLicenceAccepted(variant.id, licence?.id ?? "", acceptedTick);
    const download = status.download;
    const speed = measuredSpeed(variant);
    const openLicence = licence ? () => setLicenceFor(entry) : undefined;
    const makes = <MakesChips makes={variant.makes} />;
    const licenceChip = licence ? <LicenceChip licence={licence} onOpen={openLicence} /> : null;

    const badges = (
      <>
        {platformsForHost(variant.platforms, runtime?.lane).map((platform) => (
          <span key={platform} className="badge muted">
            {platform === "apple-silicon"
              ? t("musicModels.platform.appleSilicon", { defaultValue: "Apple Silicon" })
              : platform === "cuda"
                ? t("musicModels.platform.cuda", { defaultValue: "CUDA" })
                : platform === "cpu"
                  ? t("musicModels.platform.cpu", { defaultValue: "CPU" })
                  : platform}
          </span>
        ))}
      </>
    );

    const cells = [
      licenceChip,
      <span title={entry.sizeTitle ?? undefined}>{entry.sizeLabel}</span>,
      rowUnavailable ? (
        // Where this row's lane does not exist no run is possible: say so instead of the generic fit chip.
        <span className="media-model-memory models-memory-cell">
          <span
            className="fit-badge fit-badge--unknown"
            data-fit-status="unknown"
            title={rowUnavailableText}
            aria-label={`${unsupportedBadge(tf)}. ${rowUnavailableText}`}
          >
            {unsupportedBadge(tf)}
          </span>
        </span>
      ) : (
        <ModelMemoryCell
          memory={entry.memory}
          fit={entry.fit}
          pendingLabel={t("musicModels.memory.pending", { defaultValue: "not estimated" })}
          pendingTitle={t("musicModels.memory.pendingTitle", { defaultValue: "No memory figure for this model yet." })}
        />
      ),
    ];

    const statusCell = needsLicence ? (
      <ModelStatusPill kind="incomplete" label={t("licence.status.needs", { defaultValue: "Needs licence" })} />
    ) : undefined;

    const actions = needsLicence ? (
      <div className="media-model-actions model-download-controls">
        <button type="button" className="primary-button model-row-action" onClick={openLicence}>
          {t("licence.action.accept", { defaultValue: "Accept licence" })}
        </button>
      </div>
    ) : (
      <ModelDownloadControls
        status={status}
        name={entry.name}
        canDownload={!rowUnavailable}
        onDownload={() => void music.startDownload(entry.downloadKey)}
        onPause={() => void music.pauseDownload(download?.repo ?? entry.downloadKey)}
        onCancel={() => {
          void confirmAndDeleteDownload(entry.name, download?.downloadedGb, () => void music.deleteDownload(entry.deleteTarget, true));
        }}
        onDeleteModel={() => {
          void confirmAndDelete(entry, (repo) => void music.deleteDownload(repo));
        }}
        launch={{
          id: "studio",
          icon: "generate",
          label: t("musicModels.action.openInStudio", { defaultValue: "Open in Studio" }),
          onClick: () => music.openStudio(entry.id),
        }}
        menu={
          entry.link
            ? [
                {
                  id: "huggingFace",
                  icon: "huggingFace",
                  label: t("musicModels.action.openHuggingFace", { defaultValue: "Open on Hugging Face" }),
                  onClick: () => onOpenExternalUrl(entry.link as string),
                },
              ]
            : undefined
        }
      />
    );

    const detail = () => (
      <>
        {entry.note ? <p className="models-card__note">{entry.note}</p> : null}
        <ModelDetailList
          items={[
            ...hubStatsItems(entry.repo),
            {
              label: t("musicModels.detail.speed", { defaultValue: "Speed" }),
              value: speed.measured
                ? t("models.speed.measured", { defaultValue: "About {rate} s of audio per second on this machine", rate: speed.rate })
                : t("models.speed.unknown", { defaultValue: "Speed not measured yet" }),
            },
            rowUnavailable
              ? { label: t("musicModels.detail.fit", { defaultValue: "Fit on this machine" }), value: unsupportedBadge(tf) }
              : entry.fit
              ? {
                  label: t("musicModels.detail.fit", { defaultValue: "Fit on this machine" }),
                  value: `${fitLabel(entry.fit, tLibrary)}${entry.fit.reason ? ` · ${entry.fit.reason}` : ""}`,
                }
              : null,
            licence
              ? {
                  label: t("musicModels.detail.licence", { defaultValue: "Licence" }),
                  value: (
                    <ul className="music-models__licence-lines">
                      {(licence.summaryLines ?? [licence.name]).map((line) => (
                        <li key={line}>{line}</li>
                      ))}
                    </ul>
                  ),
                }
              : null,
            variant.sizeNote ? { label: t("musicModels.detail.size", { defaultValue: "Download" }), value: variant.sizeNote } : null,
            variant.licence?.attribution
              ? { label: t("musicModels.detail.attribution", { defaultValue: "Attribution" }), value: <LicenceAttribution licence={variant.licence} onOpenExternalUrl={onOpenExternalUrl} /> }
              : null,
            (variant.requires ?? []).length > 0
              ? { label: t("musicModels.detail.requires", { defaultValue: "Also needs" }), value: (variant.requires ?? []).join(", ") }
              : null,
            { label: t("musicModels.detail.repo", { defaultValue: "Repository" }), value: <code>{entry.repo}</code> },
          ]}
        />
        <div className="button-row">
          {licence?.url ? (
            <button type="button" className="secondary-button" onClick={() => onOpenExternalUrl(licence.url as string)}>
              {t("licence.screen.readFull", { defaultValue: "Read the full licence" })}
            </button>
          ) : null}
          {entry.link ? (
            <button type="button" className="secondary-button" onClick={() => onOpenExternalUrl(entry.link as string)}>
              {t("musicModels.detail.openModelCard", { defaultValue: "Open model card" })}
            </button>
          ) : null}
        </div>
      </>
    );

    const downloadCallout =
      status.state === "failed" && download?.error ? (
        <div className="media-model-row-detail callout error">
          <p>{t("musicModels.downloadFailed", { defaultValue: "The download did not finish." })}</p>
          <p className="muted-text">{download.error}</p>
          <details className="debug-details">
            <summary>{t("error.technicalDetails", { defaultValue: "Technical details" })}</summary>
            <pre className="install-log-terminal">{download.error}</pre>
          </details>
        </div>
      ) : null;
    // A row with a pack of its own also needs that pack, offered once the licence is accepted.
    const callouts =
      (variant.kind === "sound" || variant.pack === "acemusic") && !needsLicence ? (
        <>
          {downloadCallout}
          {variant.kind === "sound" ? <SoundPackNotice music={music} /> : <AceMusicPackNotice music={music} />}
        </>
      ) : (
        downloadCallout
      );

    return (
      <ModelCard
        key={entry.id}
        entry={entry}
        status={status}
        purpose={makes}
        badges={badges}
        cells={cells}
        statusCell={statusCell}
        actions={actions}
        detail={detail}
        expanded={expanded.has(entry.id)}
        onToggleExpanded={() => toggleExpanded(entry.id)}
        callouts={callouts}
      />
    );
  }

  const installedCount = entries.filter((entry) => entry.availableLocally && entry.source.kind !== "sound").length;
  // Opened from a film's Music card: the film's pick comes first, while it is not installed (B1549).
  const filmPick = filmMusicPick(fromFilm, entries);
  // The model Music and Audio > Studio recommends: the catalogue's pick for the Studio's mode.
  const advised = recommendedFor(music.variants, music.studio.form.mode === "song" ? "song" : "instrumental");
  const recommended = filmPick?.source ?? music.variants.find((variant) => variant.id === advised?.id) ?? music.selectedVariant;
  const recommendedEntry = filmPick ?? entries.find((entry) => entry.id === recommended?.id) ?? null;
  const recommendedLicence = recommendedEntry ? licenceOf(recommendedEntry) : null;
  const recommendedNeedsLicence = Boolean(recommendedLicence?.gated || recommendedLicence?.acceptInApp)
    && !isLicenceAccepted(recommended?.id ?? "", recommendedLicence?.id ?? "", acceptedTick);
  const firstRunFacts = recommended
    ? { name: recommended.name, size: `${recommended.sizeGb.toFixed(1)} GB`, licence: recommended.licence?.name ?? "" }
    : null;
  const firstRun =
    backendOnline && music.catalogLoaded && !unavailable && (installedCount === 0 || filmPick) && recommended
      && firstRunFacts && !downloads[recommended.repo] ? (
      <div className="callout quiet music-models__first-run">
        <p>
          {filmPick && fromFilm
            ? t("musicModels.empty.filmPick", {
              defaultValue: "{film} makes its music with {name} ({size}, {licence}).",
              film: fromFilm.film,
              ...firstRunFacts,
            })
            : t("musicModels.empty.firstRun", {
              defaultValue: "Pick a music model to start. {name} ({size}, {licence}) fits this machine.",
              ...firstRunFacts,
            })}
        </p>
        <div className="button-row">
          {recommendedNeedsLicence && recommendedEntry ? (
            <button type="button" className="primary-button" onClick={() => setLicenceFor(recommendedEntry)}>
              {t("licence.action.accept", { defaultValue: "Accept licence" })}
            </button>
          ) : (
            <button type="button" className="primary-button" onClick={() => void music.startDownload(recommended.repo)}>
              {t("musicModels.empty.firstRunAction", { defaultValue: "Download {name}", name: recommended.name })}
            </button>
          )}
        </div>
      </div>
    ) : null;

  const openStudioButton = (
    <button type="button" className="primary-button" onClick={() => music.openStudio(music.selectedVariant?.id)}>
      {t("musicModels.openStudio", { defaultValue: "Open Studio" })}
    </button>
  );

  const licence = licenceFor ? licenceOf(licenceFor) : null;

  return (
    <>
      <ModelsPage<MusicModelEntry>
        className="music-models-page"
        headerActions={openStudioButton}
        beforeList={
          <>
            {unavailable ? (
              <div className="callout warning music-models__unavailable" role="status">
                <p>{t("musicModels.unavailable", { defaultValue: "Music needs an Apple Silicon Mac or an NVIDIA GPU." })}</p>
                <p className="muted-text">{unavailableText}</p>
              </div>
            ) : null}
            {!unavailable ? <MusicPackBanner music={music} /> : null}
            {music.downloadPollError ? (
              <div className="callout warning" role="alert">
                <p>{t("musicModels.downloadStatusLost", { defaultValue: "Download progress can no longer be read. Reopen this page to check again." })}</p>
                <p className="muted-text">{music.downloadPollError}</p>
              </div>
            ) : null}
            {firstRun}
          </>
        }
        entries={entries}
        resolveStatus={(entry) => resolveModelStatus(entry, { download: downloads[entry.downloadKey] })}
        search={{
          value: search,
          onChange: setSearch,
          placeholder: t("musicModels.search", { defaultValue: "Search models, licence, what they make" }),
        }}
        matches={musicEntryMatchesQuery}
        groups={groups}
        availability={availability}
        onAvailabilityChange={onAvailabilityChange}
        sortOptions={sortOptions}
        sortId={sortId}
        sortDir={sortDir}
        defaultSortId="fit"
        onSortChange={(id, dir) => {
          setSortId(id);
          setSortDir(dir);
        }}
        onClearFilters={() => {
          setSearch("");
          setMakesFilter("all");
          setLicenceFilter("all");
        }}
        columns={columns}
        gridTemplate={MODELS_ROW_GRID}
        renderRow={renderRow}
        emptyCatalog={
          lists.state === "failed" ? <MusicListsFailed retrying={lists.retrying} onRetry={lists.retry} />
            : lists.state === "loading" ? t("musicStudio.loading", { defaultValue: "Loading the music models…" })
              : t("musicModels.empty.catalog", { defaultValue: "No music models in the catalog yet." })
        }
        emptyByAvailability={{
          installed: t("musicModels.empty.installed", { defaultValue: "No music models installed yet. Pick one from the available models to download it." }),
          downloading: t("musicModels.empty.downloading", { defaultValue: "No music model is downloading." }),
          attention: t("musicModels.empty.attention", { defaultValue: "No music model needs attention." }),
        }}
      />
      {licenceFor && licence ? (
        <LicenceScreen
          entry={{ name: licenceFor.name }}
          licence={licence}
          accepted={isLicenceAccepted(licenceFor.source.id, licence.id, acceptedTick)}
          onAccept={() => {
            rememberLicenceAccepted(licenceFor.source.id, licence.id);
            setAcceptedTick((tick) => tick + 1);
            setLicenceFor(null);
          }}
          onDismiss={() => setLicenceFor(null)}
          onOpenHub={() => onOpenExternalUrl(licenceFor.link ?? licenceFor.source.link)}
          onOpenFull={() => onOpenExternalUrl(licence.url ?? licenceFor.source.link)}
        />
      ) : null}
    </>
  );
}
