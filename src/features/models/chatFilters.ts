/**
 * The catalogue filters of Chat > Models: capability, format, backend and
 * acceleration, with their options counted over the rows a search matches.
 */

import type { TFunction } from "i18next";
import { CAPABILITY_META } from "../../constants";
import { isMemorySaverStrategy } from "../../components/runtimeSupport";
import type { ModelFilterGroup } from "../../components/models";
import {
  CHAT_ACCEL_FILTERS,
  makeChatAccelPredicate,
  type ChatAccelCompat,
  type ChatModelEntry,
} from "../../components/models/adapters/chat";

const ALL = "all";
const toValue = (value: string | null): string => value ?? ALL;
const fromValue = (value: string): string | null => (value === ALL ? null : value);

export interface ChatFilterInput {
  t: TFunction<"library">;
  /** Rows this machine shows that match the search, before these filters. */
  searchMatched: ChatModelEntry[];
  /** Formats of rows that are not catalogue rows (Hugging Face results). */
  extraFormats: string[];
  accelCompat: ChatAccelCompat;
  capFilter: string | null;
  onCapFilterChange: (value: string | null) => void;
  formatFilter: string | null;
  onFormatFilterChange: (value: string | null) => void;
  backendFilter: string | null;
  onBackendFilterChange: (value: string | null) => void;
  accelFilter: string | null;
  onAccelFilterChange: (value: string | null) => void;
}

export function chatFilterGroups({
  t,
  searchMatched,
  extraFormats,
  accelCompat,
  capFilter,
  onCapFilterChange,
  formatFilter,
  onFormatFilterChange,
  backendFilter,
  onBackendFilterChange,
  accelFilter,
  onAccelFilterChange,
}: ChatFilterInput): ModelFilterGroup<ChatModelEntry>[] {
  const accelPredicate = makeChatAccelPredicate(accelCompat);
  const capabilityOrder = Object.keys(CAPABILITY_META);
  const presentCapabilities = new Set(searchMatched.flatMap((entry) => entry.capabilities ?? []));
  const formats = [...new Set([...searchMatched.map((entry) => entry.source.displayFormat), ...extraFormats].filter(Boolean))].sort();
  const backends = [...new Set(searchMatched.map((entry) => entry.source.displayBackend).filter(Boolean))].sort();
  const accelChips = CHAT_ACCEL_FILTERS.filter((chip) => accelCompat.appleSilicon !== false || !chip.appleOnly);

  return [
    {
      id: "capability",
      label: t("models.chat.filter.capability", { defaultValue: "Capability" }),
      kind: "chips",
      value: toValue(capFilter),
      defaultValue: ALL,
      options: [
        { value: ALL, label: t("onlineModels.filter.all", { defaultValue: "All" }) },
        ...capabilityOrder
          .filter((capability) => presentCapabilities.has(capability))
          .map((capability) => ({
            value: capability,
            label: t(`onlineModels.capability.short.${capability}`, { defaultValue: CAPABILITY_META[capability]?.shortLabel ?? capability }),
            title: t(`onlineModels.capability.title.${capability}`, { defaultValue: CAPABILITY_META[capability]?.title ?? capability }),
            color: CAPABILITY_META[capability]?.color,
          })),
      ],
      onChange: (value) => onCapFilterChange(fromValue(value)),
      predicate: (entry, value) => (entry.capabilities ?? []).includes(value),
    },
    {
      id: "format",
      label: t("models.chat.filter.format", { defaultValue: "Format" }),
      kind: "chips",
      value: toValue(formatFilter),
      defaultValue: ALL,
      options: [
        { value: ALL, label: t("onlineModels.filter.allFormats", { defaultValue: "All formats" }) },
        ...formats.map((format) => ({ value: format, label: format })),
      ],
      onChange: (value) => onFormatFilterChange(fromValue(value)),
      predicate: (entry, value) => entry.source.displayFormat === value,
      hideBelow: 3,
    },
    {
      id: "backend",
      label: t("models.chat.filter.backend", { defaultValue: "Backend" }),
      kind: "chips",
      value: toValue(backendFilter),
      defaultValue: ALL,
      options: [
        { value: ALL, label: t("myModels.filter.allBackends", { defaultValue: "All backends" }) },
        ...backends.map((backend) => ({ value: backend, label: backend })),
      ],
      onChange: (value) => onBackendFilterChange(fromValue(value)),
      predicate: (entry, value) => entry.source.displayBackend === value,
      hideBelow: 3,
    },
    {
      id: "acceleration",
      label: t("models.chat.filter.acceleration", { defaultValue: "Acceleration" }),
      kind: "chips",
      value: toValue(accelFilter),
      defaultValue: ALL,
      options: [
        { value: ALL, label: t("onlineModels.filter.allAccel", { defaultValue: "All acceleration" }) },
        ...accelChips.map((chip) => {
          const count = searchMatched.filter((entry) => accelPredicate(entry, chip.id)).length;
          // TurboQuant shrinks the KV cache; it does not speed anything up.
          const memorySaver = isMemorySaverStrategy(chip.id);
          const label = memorySaver
            ? t("onlineModels.accelFilter.memorySaverLabel", { defaultValue: "{label} · memory saver", label: chip.label })
            : chip.label;
          const title = memorySaver
            ? t("onlineModels.accelFilter.memorySaverTooltip", {
                defaultValue:
                  "Show models that can use {label}, a KV-cache memory saver: long chats fit in less RAM, but generation is slower than Native ({count})",
                label: chip.label,
                count,
              })
            : chip.id === "dflash" && count === 0
              ? t("myModels.strategy.dflashEmptyTooltip", {
                  defaultValue:
                    "DFlash speculative-decode drafts only exist for specific base models: "
                    + "Qwen/Qwen3-{4B,8B}, Qwen/Qwen3-Coder-{4B,8B,30B-A3B,Next}, Qwen/Qwen3.5-{4B,7B,9B,14B,27B,35B-A3B}, "
                    + "Qwen/Qwen3.6-35B-A3B, meta-llama/Llama-3.1-8B-Instruct, gpt-oss-{20B,120B}, moonshotai/Kimi-K2.5. "
                    + "Fine-tunes typically don't match. Download a base model from the Models page to enable DFlash.",
                })
              : t("onlineModels.accelFilter.tooltip", {
                  defaultValue: "Show {label}-compatible models ({count})",
                  label: chip.label,
                  count,
                });
          return { value: chip.id, label, count, title, color: chip.color };
        }),
      ],
      onChange: (value) => onAccelFilterChange(fromValue(value)),
      predicate: (entry, value) => accelPredicate(entry, value),
    },
  ];
}
