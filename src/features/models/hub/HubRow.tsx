/**
 * One Hugging Face repository as a row of the Chat Models table, and the
 * cells a catalogue row shares with it while searching.
 */

import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { loadModel, resolveHfModel, type DownloadStatus, type ResolvedHfModel } from "../../../api";
import {
  FitBadge,
  ModelCard,
  ModelDownloadControls,
  confirmAndDeleteDownload,
  resolveModelStatus,
  type ModelEntry,
  type ModelLaunchAction,
} from "../../../components/models";
import { ModelsTableContext } from "../../../components/models/modelsTableContext";
import type { HubModel, HubRepoDetail } from "../../../types";
import { HubRepoPanel } from "./HubRepoPanel";
import { downloadIfWanted } from "./downloadGuard";
import { chosenQuant, downloadFileFor, formatCount, gbText, relativeAge, rowFit } from "./hubData";
import type { HubSearchState } from "../../../hooks/useHubSearch";

const NO_DETAIL_CELLS = { detailCells: [] };

/** Asks for a repo's sizes once the row comes into view. */
export function DetailTrigger({ repo, onVisible }: { repo: string; onVisible: (repo: string) => void }) {
  const ref = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    const node = ref.current;
    if (!node || typeof IntersectionObserver === "undefined") return;
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) onVisible(repo);
      },
      { rootMargin: "200px" },
    );
    observer.observe(node);
    return () => observer.disconnect();
  }, [repo, onVisible]);
  return <span ref={ref} className="hub-trigger" aria-hidden="true" />;
}

export function statCells(model: HubModel | undefined, locale: string) {
  return [
    <>{model ? formatCount(model.downloads, locale) : "–"}</>,
    <>{model ? formatCount(model.likes, locale) : "–"}</>,
    <span title={model?.lastModified ?? undefined}>{model ? relativeAge(model.lastModified, locale) : "–"}</span>,
  ];
}

export interface HubRowActions {
  onDownload: (repo: string, file?: string) => void;
  onPause: (repo: string) => void;
  onCancel: (repo: string) => void;
  onOpenExternalUrl: (url: string) => void;
}

export interface HubRowProps extends HubRowActions {
  model: HubModel;
  hub: HubSearchState;
  download: DownloadStatus | undefined;
  installed: boolean;
  launch: ModelLaunchAction;
  overflow: ModelLaunchAction[];
  expanded: boolean;
  onToggle: () => void;
}

function SizeCell({ detail, picked }: { detail: HubRepoDetail | null | undefined; picked: string | undefined }) {
  const { t } = useTranslation("library");
  if (detail === undefined || detail === null) return <span className="muted-text">...</span>;
  if (detail.error) return <span className="muted-text" title={detail.error.message}>–</span>;
  const quant = chosenQuant(detail, picked);
  const fit = rowFit(detail, quant);
  const bytes = quant?.bytes ?? detail.whole?.bytes;
  if (bytes === undefined) return <span className="muted-text">{t("models.hub.seeFiles", { defaultValue: "See files" })}</span>;
  return (
    <span className="hub-size">
      <span>
        {quant ? <code>{quant.label}</code> : null} {gbText(bytes)}
      </span>
      <FitBadge fit={fit} />
    </span>
  );
}

function FormatCell({ model, detail }: { model: HubModel; detail: HubRepoDetail | null | undefined }) {
  const { t } = useTranslation("library");
  const quants = detail?.quants ?? [];
  const first = quants[0];
  const last = quants[quants.length - 1];
  return (
    <>
      <span>{model.format}</span>
      {first && last ? (
        <small title={`${gbText(first.bytes)} – ${gbText(last.bytes)}`}>
          {t("models.hub.sizeCount", { defaultValue: "{count, plural, one {# size} other {# sizes}}", count: quants.length })}
        </small>
      ) : null}
    </>
  );
}

export function HubRow({
  model,
  hub,
  download,
  installed,
  launch,
  overflow,
  expanded,
  onToggle,
  onDownload,
  onPause,
  onCancel,
  onOpenExternalUrl,
}: HubRowProps) {
  const { t, i18n } = useTranslation("library");
  const detail = hub.details[model.repo];
  const picked = hub.picked[model.repo];
  const quant = chosenQuant(detail, picked);
  const entry = {
    id: `hub:${model.repo}`,
    area: "chat",
    name: model.name,
    // The provider is on the row already; leaving it out here keeps the open row from repeating it.
    provider: "",
    repo: model.repo,
    note: null,
    hostCompatible: true,
    bestFit: false,
  } as unknown as ModelEntry;
  const status = resolveModelStatus(
    { availableLocally: installed, hasLocalData: false, installedByRuntime: false, loaded: false },
    { download },
  );
  // A paused or failed download goes on with the files it started with, unless another size was picked since.
  const file = downloadFileFor(status.state, quant?.file, picked, download?.file);
  const resuming = file === undefined && (status.state === "paused" || status.state === "failed");
  const bytes = quant?.downloadBytes ?? detail?.whole?.bytes;
  // Read, and nothing in it can be fetched as one size: no Download button (the menu opens it on Hugging Face).
  const nothingToFetch = Boolean(detail && !detail.error && !quant && !detail.whole);
  const gated = model.gated ? <span className="badge muted">{t("models.hub.gated", { defaultValue: "Gated" })}</span> : null;
  const kindLabel: Record<string, string> = {
    quantized: t("models.hub.kind.quantized", { defaultValue: "Quantized" }),
    uncensored: t("models.hub.kind.uncensored", { defaultValue: "Uncensored" }),
    finetune: t("models.hub.kind.finetune", { defaultValue: "Fine-tune" }),
    original: t("models.hub.kind.original", { defaultValue: "Original" }),
    adapter: t("models.hub.kind.adapter", { defaultValue: "Adapters and drafts" }),
  };
  const purpose = (
    <>
      <span>{model.provider}</span>
      <span className="badge muted">{t("models.hub.source", { defaultValue: "Hugging Face" })}</span>
      {model.kind !== "quantized" ? <span className="badge muted">{kindLabel[model.kind]}</span> : null}
      {gated}
    </>
  );
  const cells = [
    <>
      <FormatCell model={model} detail={detail} />
      <DetailTrigger repo={model.repo} onVisible={hub.loadDetail} />
    </>,
    <SizeCell detail={detail} picked={picked} />,
    ...statCells(model, i18n.language),
  ];
  const actions = (
    <ModelDownloadControls
      status={status}
      name={model.name}
      row={model.repo}
      canDownload={!nothingToFetch}
      labels={quant ? { download: t("models.hub.downloadQuantAria", { defaultValue: "Download {quant}", quant: quant.label }) } : undefined}
      onDownload={() =>
        void downloadIfWanted(
          { name: quant ? `${model.name} ${quant.label}` : model.name, size: bytes ? gbText(bytes) : "", fit: resuming ? null : rowFit(detail, quant), freeBytes: detail?.freeBytes },
          t,
          () => onDownload(model.repo, file),
        )
      }
      onPause={() => onPause(model.repo)}
      onCancel={() => void confirmAndDeleteDownload(model.name, download?.downloadedGb, () => onCancel(model.repo))}
      launch={launch}
      overflow={overflow}
      menu={[
        {
          id: "openHub",
          icon: "huggingFace",
          label: t("onlineModels.action.openOnHF", { defaultValue: "Open on Hugging Face" }),
          onClick: () => onOpenExternalUrl(model.link),
        },
      ]}
    />
  );
  return (
    <ModelsTableContext.Provider value={NO_DETAIL_CELLS}>
      <ModelCard
        entry={entry}
        status={status}
        purpose={purpose}
        cells={cells}
        actions={actions}
        detail={() => (
          <HubRepoPanel
            repo={model.repo}
            link={model.link}
            model={model}
            detail={detail}
            picked={picked}
            onPick={hub.pick}
            onLoadDetail={hub.loadDetail}
            readme={hub.readmes[model.repo]}
            onLoadReadme={hub.loadReadme}
            download={download}
            onDownload={onDownload}
            onOpenExternalUrl={onOpenExternalUrl}
            extra={hub.exact ? <HubDirectLoad repo={model.repo} /> : null}
          />
        )}
        expanded={expanded}
        onToggleExpanded={onToggle}
        callouts={
          status.state === "failed" && download?.error ? (
            <div className="media-model-row-detail callout error">
              <p>{download.error}</p>
            </div>
          ) : null
        }
      />
    </ModelsTableContext.Provider>
  );
}

/** For a pasted repo: what would run it, and loading it without downloading first. */
export function HubDirectLoad({ repo }: { repo: string }) {
  const { t } = useTranslation("library");
  const [resolved, setResolved] = useState<ResolvedHfModel | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [loaded, setLoaded] = useState(false);

  useEffect(() => {
    let cancelled = false;
    setResolved(null);
    setError(null);
    setLoaded(false);
    resolveHfModel(repo)
      .then((answer) => {
        if (!cancelled) setResolved(answer);
      })
      .catch((err: unknown) => {
        if (!cancelled) setError(err instanceof Error ? err.message : String(err));
      });
    return () => {
      cancelled = true;
    };
  }, [repo]);

  const runnable = resolved?.backend === "llama.cpp" || resolved?.backend === "mlx";

  async function load() {
    if (!resolved) return;
    setBusy(true);
    setError(null);
    try {
      await loadModel({
        modelRef: resolved.repo,
        modelName: resolved.label,
        canonicalRepo: resolved.repo, // never matched to a catalogue row by name (FU-041)
        backend: resolved.backend,
        contextTokens: resolved.contextTokens,
        source: "custom",
      });
      setLoaded(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : t("models.hub.load.failed", { defaultValue: "Load failed." }));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="hub-direct">
      {error ? <div className="callout error"><p>{error}</p></div> : null}
      {resolved ? (
        <>
          <p className="hub-direct__facts">
            <span className="badge muted">{resolved.backend}</span>
            {resolved.capabilities.vision ? <span className="badge muted">{t("onlineModels.hub.visionTag", { defaultValue: "vision" })}</span> : null}
            <span className="muted-text">{t("models.hub.load.context", { defaultValue: "{count} context", count: String(resolved.contextTokens) })}</span>
          </p>
          {resolved.warnings.length > 0 ? (
            <div className="callout warning">
              {resolved.warnings.map((warning) => <p key={warning}>{warning}</p>)}
            </div>
          ) : null}
          <button
            type="button"
            className="secondary-button"
            disabled={busy || !runnable}
            title={
              runnable
                ? t("models.hub.load.hint", { defaultValue: "The engine fetches the files it needs and loads them; it picks the size itself." })
                : t("models.hub.load.notRunnable", { defaultValue: "This repository cannot run directly on this machine." })
            }
            onClick={() => void load()}
          >
            {busy
              ? t("models.hub.load.loading", { defaultValue: "Loading..." })
              : t("models.hub.load.action", { defaultValue: "Load without downloading first" })}
          </button>
          {loaded ? <p className="muted-text">{t("models.hub.load.done", { defaultValue: "Loaded {label}.", label: resolved.label })}</p> : null}
        </>
      ) : null}
    </div>
  );
}
