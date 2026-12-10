/**
 * The sort orders of Chat > Models when nothing is being searched.
 */

import type { TFunction } from "i18next";
import { statusSortRank, type ModelSortOption, type SortDir } from "../../components/models";
import {
  chatContextSortKey,
  type ChatModelEntry,
  type ChatModelsSort,
} from "../../components/models/adapters/chat";

function directionLabel(dir: SortDir, t: TFunction<"library">): string {
  return dir === "asc"
    ? t("imageModels.sort.direction.ascending", { defaultValue: "ascending" })
    : t("imageModels.sort.direction.descending", { defaultValue: "descending" });
}

/** Sort options; ids are ``ChatModelsSort`` so ``useModels`` keeps the
 * choice across tab switches. Rows without a number go last. */
export function chatSortOptions(t: TFunction<"library">): ModelSortOption<ChatModelEntry>[] {
  const text = (left: string, right: string) => left.localeCompare(right);
  const numeric = (
    id: ChatModelsSort,
    label: string,
    desc: string,
    asc: string,
    value: (entry: ChatModelEntry) => number | null | undefined,
  ): ModelSortOption<ChatModelEntry> => ({
    id,
    label,
    defaultDir: "desc",
    summary: (dir) => (dir === "desc" ? desc : asc),
    value: (row) => value(row.entry),
  });
  return [
    {
      id: "release",
      label: t("models.chat.sort.release", { defaultValue: "Newest released" }),
      defaultDir: "desc",
      summary: (dir) =>
        dir === "desc"
          ? t("imageModels.sort.newestFirst", { defaultValue: "newest released first" })
          : t("imageModels.sort.oldestFirst", { defaultValue: "oldest released first" }),
      compare: (a, b) => text(a.entry.releaseSortKey, b.entry.releaseSortKey),
    },
    {
      id: "name",
      label: t("models.chat.sort.name", { defaultValue: "Name" }),
      defaultDir: "asc",
      summary: (dir) =>
        dir === "asc"
          ? t("imageModels.sort.nameAsc", { defaultValue: "name A-Z" })
          : t("imageModels.sort.nameDesc", { defaultValue: "name Z-A" }),
      compare: (a, b) => text(a.entry.name, b.entry.name),
    },
    {
      id: "format",
      label: t("models.chat.sort.format", { defaultValue: "Format" }),
      defaultDir: "asc",
      summary: (dir) => t("models.chat.sort.formatDir", { defaultValue: "format {direction}", direction: directionLabel(dir, t) }),
      compare: (a, b) => text(a.entry.source.displayFormat, b.entry.source.displayFormat),
    },
    {
      id: "backend",
      label: t("models.chat.sort.backend", { defaultValue: "Backend" }),
      defaultDir: "asc",
      summary: (dir) => t("models.chat.sort.backendDir", { defaultValue: "backend {direction}", direction: directionLabel(dir, t) }),
      compare: (a, b) => text(a.entry.source.displayBackend, b.entry.source.displayBackend),
    },
    numeric(
      "size",
      t("models.chat.sort.size", { defaultValue: "Largest size" }),
      t("imageModels.sort.largestFirst", { defaultValue: "largest size first" }),
      t("imageModels.sort.smallestFirst", { defaultValue: "smallest size first" }),
      (entry) => entry.sizeGb,
    ),
    numeric(
      "ram",
      t("models.chat.sort.ram", { defaultValue: "Highest RAM" }),
      t("models.chat.sort.ramDesc", { defaultValue: "highest RAM first" }),
      t("models.chat.sort.ramAsc", { defaultValue: "lowest RAM first" }),
      (entry) => entry.source.ramGb,
    ),
    numeric(
      "compressed",
      t("models.chat.sort.compressed", { defaultValue: "Highest compressed RAM" }),
      t("models.chat.sort.compressedDesc", { defaultValue: "highest compressed RAM first" }),
      t("models.chat.sort.compressedAsc", { defaultValue: "lowest compressed RAM first" }),
      (entry) => entry.source.compressedGb,
    ),
    numeric(
      "context",
      t("models.chat.sort.context", { defaultValue: "Longest context" }),
      t("models.chat.sort.contextDesc", { defaultValue: "longest context first" }),
      t("models.chat.sort.contextAsc", { defaultValue: "shortest context first" }),
      chatContextSortKey,
    ),
    numeric(
      "modified",
      t("models.chat.sort.modified", { defaultValue: "Recently modified" }),
      t("models.chat.sort.modifiedDesc", { defaultValue: "recently modified first" }),
      t("models.chat.sort.modifiedAsc", { defaultValue: "least recently modified first" }),
      (entry) => entry.source.modifiedAt,
    ),
    {
      id: "status",
      label: t("models.chat.sort.status", { defaultValue: "Status" }),
      defaultDir: "asc",
      summary: (dir) => t("imageModels.sort.statusDir", { defaultValue: "status {direction}", direction: directionLabel(dir, t) }),
      compare: (a, b) => statusSortRank(a.status) - statusSortRank(b.status),
    },
  ];
}
