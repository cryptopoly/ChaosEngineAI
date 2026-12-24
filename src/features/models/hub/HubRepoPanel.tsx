/**
 * The open part of a Hub row: the sizes of the repository with how each
 * fits this machine, and its model card, files and details in tabs.
 */

import { useEffect, useRef, useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import type { TFunction } from "i18next";
import type { DownloadStatus } from "../../../api";
import { FitBadge, readFit, type Fit } from "../../../components/models";
import { useRowFocus } from "../../../components/models/useRowFocus";
import { guardClicks } from "../../../utils/clickGuard";
import type { HubModel, HubQuant, HubReadme, HubRepoDetail } from "../../../types";
import { HubReadmePanel } from "./HubReadme";
import { downloadIfWanted, unfitReason } from "./downloadGuard";
import { chosenQuant, formatCount, gbText, relativeAge, rowFit } from "./hubData";
import "./hub.css";

export type HubTab = "card" | "files" | "details";

export interface HubRepoPanelProps {
  repo: string;
  link: string;
  /** ``null`` while loading, absent before it was asked for. */
  detail: HubRepoDetail | null | undefined;
  model?: HubModel | null;
  picked: string | undefined;
  onPick: (repo: string, file: string) => void;
  onLoadDetail: (repo: string, force?: boolean) => void;
  readme: HubReadme | null | undefined;
  onLoadReadme: (repo: string) => void;
  download: DownloadStatus | undefined;
  onDownload: (repo: string, file?: string) => void;
  onOpenExternalUrl: (url: string) => void;
  /** Extra actions under the sizes (loading a pasted repo straight away). */
  extra?: ReactNode;
  defaultTab?: HubTab;
}

/** The bar's full width is a quarter more than the memory this machine can give, so the mark sits at 80 %. */
const BAR_SCALE = 1.25;

function MemoryBar({ fit }: { fit: Fit | null }) {
  if (!fit || fit.needGb === null || !(fit.usableGb > 0)) return <span className="muted-text">–</span>;
  const width = Math.min(100, (fit.needGb / (fit.usableGb * BAR_SCALE)) * 100);
  return (
    <span className="hub-bar">
      <span className="hub-bar__track" aria-hidden="true">
        <span className={`hub-bar__fill hub-bar__fill--${fit.status}${fit.offload ? " is-offload" : ""}`} style={{ width: `${width}%` }} />
        <span className="hub-bar__mark" style={{ left: `${100 / BAR_SCALE}%` }} />
      </span>
      <span className="hub-bar__value">{fit.needGb.toFixed(1)} GB</span>
    </span>
  );
}

function downloadsNote(quant: HubQuant, t: TFunction<"library">): string {
  const extras: string[] = [];
  if (quant.projector) extras.push(t("models.hub.note.projector", { defaultValue: "one vision projector" }));
  if (quant.drafters.length > 0) {
    extras.push(
      t("models.hub.note.drafters", {
        defaultValue: "{count, plural, one {# speculative draft file} other {# speculative draft files}}",
        count: quant.drafters.length,
      }),
    );
  }
  return extras.length > 0
    ? t("models.hub.note.partsAndExtras", {
        defaultValue: "Downloads only the files of {quant}, plus {extras} ({size} in all), not the whole repository.",
        quant: quant.label,
        extras: extras.join(", "),
        size: gbText(quant.downloadBytes),
      })
    : t("models.hub.note.parts", {
        defaultValue: "Downloads only the files of {quant} ({size}), not the whole repository.",
        quant: quant.label,
        size: gbText(quant.downloadBytes),
      });
}

function QuantTable({
  repo,
  quants,
  selected,
  onPick,
}: {
  repo: string;
  quants: HubQuant[];
  selected: string | null;
  onPick: (repo: string, file: string) => void;
}) {
  const { t } = useTranslation("library");
  const list = useRef<HTMLDivElement>(null);
  // The list starts with the smallest sizes; show the chosen one without moving the page.
  useEffect(() => {
    const box = list.current;
    const row = box?.querySelector<HTMLElement>(".is-selected");
    if (box && row) box.scrollTop = Math.max(0, row.offsetTop - box.clientHeight / 2);
  }, [repo]);
  return (
    <div ref={list} className="hub-quants" role="radiogroup" aria-label={t("models.hub.pickSize", { defaultValue: "Pick a size" })}>
      <div className="hub-quants__head">
        <span />
        <span>{t("models.hub.column.quant", { defaultValue: "Quant" })}</span>
        <span>{t("models.hub.column.fileSize", { defaultValue: "File size" })}</span>
        <span>{t("models.hub.column.memory", { defaultValue: "Memory needed" })}</span>
        <span>{t("models.hub.column.fit", { defaultValue: "On this computer" })}</span>
      </div>
      {quants.map((quant) => {
        const fit = readFit(quant.fit);
        const checked = quant.file === selected;
        return (
          <label key={quant.file} className={`hub-quants__row${checked ? " is-selected" : ""}`} data-quant={quant.label} title={quant.file}>
            <input type="radio" name={`quant-${repo}`} checked={checked} onChange={() => onPick(repo, quant.file)} />
            <span className="hub-quants__label">
              {quant.label}
              {quant.downloaded ? <span className="badge muted">{t("models.hub.onDisk", { defaultValue: "on disk" })}</span> : null}
            </span>
            <span>{gbText(quant.bytes)}</span>
            <MemoryBar fit={fit} />
            <span><FitBadge fit={fit} /></span>
          </label>
        );
      })}
    </div>
  );
}

function DetailsTab({ detail, model }: { detail: HubRepoDetail | null | undefined; model: HubModel | null | undefined }) {
  const { t, i18n } = useTranslation("library");
  const info = detail?.info ?? model ?? null;
  if (!info) return <p className="muted-text">{t("models.hub.noDetails", { defaultValue: "No details yet." })}</p>;
  const locale = i18n.language;
  const rows: Array<[string, ReactNode]> = [
    [t("models.hub.detail.base", { defaultValue: "Base model" }), info.baseModel],
    [t("models.hub.detail.license", { defaultValue: "Licence" }), info.license],
    [t("models.hub.detail.architecture", { defaultValue: "Architecture" }), info.architecture],
    [t("models.hub.detail.parameters", { defaultValue: "Parameters" }), info.paramsB ? `${info.paramsB}B` : null],
    [t("models.hub.detail.context", { defaultValue: "Context length" }), info.contextLength?.toLocaleString(locale)],
    [t("models.hub.detail.task", { defaultValue: "Task" }), info.pipelineTag],
    [t("models.hub.detail.downloads", { defaultValue: "Downloads, last 30 days" }), formatCount(info.downloads, locale)],
    [t("models.hub.detail.likes", { defaultValue: "Likes" }), formatCount(info.likes, locale)],
    [t("models.hub.detail.created", { defaultValue: "Created" }), relativeAge(info.createdAt, locale)],
    [t("models.hub.detail.updated", { defaultValue: "Updated" }), relativeAge(info.lastModified, locale)],
    [t("models.hub.detail.tags", { defaultValue: "Tags" }), info.tags.slice(0, 16).join(", ")],
  ];
  return (
    <dl className="models-detail-list">
      {rows.filter(([, value]) => Boolean(value)).map(([label, value]) => (
        <div key={label} className="models-detail-list__row">
          <dt>{label}</dt>
          <dd>{value}</dd>
        </div>
      ))}
    </dl>
  );
}

function FilesTab({ detail, quant }: { detail: HubRepoDetail | null | undefined; quant: HubQuant | null }) {
  const { t } = useTranslation("library");
  if (!detail || detail.files.length === 0) {
    return <p className="muted-text">{t("models.hub.noFiles", { defaultValue: "The file list is not available right now." })}</p>;
  }
  const chosen = new Set<string>(detail.whole ? detail.files.map((file) => file.path) : []);
  if (quant) {
    // The parts of a split quant share the first part's name up to its number.
    const stem = quant.file.replace(/-\d{5}-of-\d{5}\.gguf$/i, "");
    for (const file of detail.files) {
      const isPart = file.path === quant.file || (quant.parts > 1 && file.path.startsWith(`${stem}-`) && /-\d{5}-of-\d{5}\.gguf$/i.test(file.path));
      if (isPart) chosen.add(file.path);
    }
    if (quant.projector) chosen.add(quant.projector.file);
    quant.drafters.forEach((drafter) => chosen.add(drafter.file));
  }
  // What the download takes comes first: a repository can list a hundred files.
  const files = [...detail.files].sort((a, b) => Number(chosen.has(b.path)) - Number(chosen.has(a.path)));
  return (
    <ul className="hub-files">
      {files.map((file) => (
        <li key={file.path} className={chosen.has(file.path) ? "is-chosen" : undefined}>
          <code>{file.path}</code>
          {chosen.has(file.path) ? <span className="badge muted">{t("models.hub.inDownload", { defaultValue: "in the download" })}</span> : null}
          <span className="muted-text">{file.sizeBytes > 1e6 ? gbText(file.sizeBytes) : ""}</span>
        </li>
      ))}
    </ul>
  );
}

export function HubRepoPanel({
  repo,
  link,
  detail,
  model,
  picked,
  onPick,
  onLoadDetail,
  readme,
  onLoadReadme,
  download,
  onDownload,
  onOpenExternalUrl,
  extra,
  defaultTab = "card",
}: HubRepoPanelProps) {
  const { t } = useTranslation("library");
  const [tab, setTab] = useState<HubTab>(defaultTab);
  const focusRef = useRowFocus(repo); // its Download moves the row up; the keyboard then goes to the row's Pause
  useEffect(() => {
    if (detail === undefined) onLoadDetail(repo, true);
  }, [repo, detail, onLoadDetail]);

  const quant = chosenQuant(detail, picked);
  const downloading = download?.state === "downloading";
  const paused = download?.state === "cancelled";
  const fit = rowFit(detail, quant);
  const unfit = unfitReason(fit, t);
  const name = repo.split("/").pop() ?? repo;

  let sizes: ReactNode;
  if (!detail) {
    sizes = <p className="muted-text">{t("models.hub.loadingSizes", { defaultValue: "Reading the repository's files..." })}</p>;
  } else if (detail.error) {
    sizes = (
      <div className="callout quiet">
        <p>{detail.error.message}</p>
        <button type="button" className="secondary-button" onClick={() => onLoadDetail(repo, true)}>
          {t("models.hub.retry", { defaultValue: "Try again" })}
        </button>
      </div>
    );
  } else if (quant) {
    const sameAsPaused = paused && (!download?.file || download.file === quant.file);
    sizes = (
      <>
        <p className="hub-panel__lead">
          <strong>{t("models.hub.pickSize", { defaultValue: "Pick a size" })}</strong>
          {fit && fit.usableGb > 0 ? (
            <span className="muted-text">
              {t("models.hub.usableMark", { defaultValue: "the mark is the {usable} GB this machine can give a model", usable: fit.usableGb.toFixed(0) })}
            </span>
          ) : null}
        </p>
        <QuantTable repo={repo} quants={detail.quants} selected={quant.file} onPick={onPick} />
        {unfit ? <p className="hub-panel__unfit">{unfit}</p> : null}
        <div className="button-row">
          <button
            type="button"
            className={unfit ? "secondary-button" : "primary-button"}
            data-testid="hub-download-quant"
            disabled={downloading || quant.downloaded}
            onClick={(event) => {
              guardClicks(event);
              void downloadIfWanted(
                { name: `${name} ${quant.label}`, size: gbText(quant.downloadBytes), fit: sameAsPaused ? null : fit, freeBytes: detail.freeBytes },
                t,
                () => onDownload(repo, quant.file),
              );
            }}
          >
            {quant.downloaded
              ? t("models.hub.quantOnDisk", { defaultValue: "{quant} is on disk", quant: quant.label })
              : downloading
                ? t("models.hub.downloadingQuant", { defaultValue: "Downloading {quant}...", quant: download?.label ?? "" })
                : sameAsPaused
                  ? t("models.hub.resumeQuant", { defaultValue: "Resume {quant}", quant: quant.label })
                  : t("models.hub.downloadQuant", { defaultValue: "Download {quant} · {size}", quant: quant.label, size: gbText(quant.downloadBytes) })}
          </button>
          <button type="button" className="secondary-button" onClick={() => onOpenExternalUrl(link)}>
            {t("onlineModels.action.openOnHF", { defaultValue: "Open on Hugging Face" })}
          </button>
        </div>
        <p className="muted-text hub-panel__note">{downloadsNote(quant, t)}</p>
      </>
    );
  } else {
    const whole = detail.whole;
    sizes = (
      <>
        {whole ? (
          <p className="hub-panel__lead">
            <strong>{t("models.hub.wholeRepo", { defaultValue: "Downloads as a whole" })}</strong>
            <span>{gbText(whole.bytes)}</span>
            <FitBadge fit={readFit(whole.fit)} />
          </p>
        ) : (
          <p className="muted-text">
            {t("models.hub.noSizes", { defaultValue: "No size in this repository can be downloaded on its own. See Files, or open it on Hugging Face." })}
          </p>
        )}
        {unfit ? <p className="hub-panel__unfit">{unfit}</p> : null}
        <div className="button-row">
          {whole ? (
            <button
              type="button"
              className={unfit ? "secondary-button" : "primary-button"}
              disabled={downloading || whole.downloaded}
              onClick={(event) => {
                guardClicks(event);
                void downloadIfWanted({ name, size: gbText(whole.bytes), fit: paused ? null : fit, freeBytes: detail.freeBytes }, t, () => onDownload(repo));
              }}
            >
              {whole.downloaded
                ? t("models.status.installed", { defaultValue: "Installed" })
                : t("models.hub.downloadWhole", { defaultValue: "Download · {size}", size: gbText(whole.bytes) })}
            </button>
          ) : null}
          <button type="button" className="secondary-button" onClick={() => onOpenExternalUrl(link)}>
            {t("onlineModels.action.openOnHF", { defaultValue: "Open on Hugging Face" })}
          </button>
        </div>
      </>
    );
  }

  const tabs: Array<[HubTab, string]> = [
    ["card", t("models.hub.tab.card", { defaultValue: "Model card" })],
    ["files", t("models.hub.tab.files", { defaultValue: "Files" })],
    ["details", t("models.hub.tab.details", { defaultValue: "Details" })],
  ];

  return (
    <div ref={focusRef} className="hub-panel" data-hub-repo={repo}>
      <div className="hub-panel__sizes">
        {sizes}
        {extra}
      </div>
      <div className="hub-panel__tabs">
        <div className="hub-tabs" role="tablist">
          {tabs.map(([id, label]) => (
            <button key={id} type="button" role="tab" aria-selected={tab === id} className={tab === id ? "is-active" : undefined} onClick={() => setTab(id)}>
              {label}
            </button>
          ))}
        </div>
        <div key={tab} className="hub-tabs__body" role="tabpanel">
          {tab === "card" ? (
            <HubReadmePanel repo={repo} readme={readme} onLoad={onLoadReadme} onOpenExternalUrl={onOpenExternalUrl} />
          ) : tab === "files" ? (
            <FilesTab detail={detail} quant={quant} />
          ) : (
            <DetailsTab detail={detail} model={model} />
          )}
        </div>
      </div>
    </div>
  );
}
