import { useState } from "react";
import { useTranslation } from "react-i18next";
import { ModelLaunchModal } from "../../components/ModelLaunchModal";
import type { BenchmarkRunPayload, PreviewMetrics, StrategyInstallLog } from "../../types";
import type { ChatModelOption } from "../../types/chat";
import type { MtplxJobState } from "../../api";
import type { TensorfoldLaunchControls } from "../../components/tensorfoldSupport";
import type { BenchmarkRunTabProps } from "./BenchmarkRunTab";

export interface BenchmarkModelPickerProps {
  showBenchmarkPicker: boolean;
  system: BenchmarkRunTabProps["workspace"]["system"];
  threadModelOptions: ChatModelOption[];
  benchmarkOption: ChatModelOption | null;
  benchmarkDraft: BenchmarkRunPayload;
  preview: PreviewMetrics;
  installingPackage: string | null;
  installLogs?: Record<string, StrategyInstallLog>;
  onInstallMtplx?: () => void;
  installingMtplx?: boolean;
  mtplxJob?: MtplxJobState | null;
  tensorfold?: TensorfoldLaunchControls;
  isAppleSilicon: boolean;
  onBenchmarkModelKeyChange: (key: string) => void;
  onBenchmarkDraftChange: <K extends keyof BenchmarkRunPayload>(key: K, value: BenchmarkRunPayload[K]) => void;
  onBenchmarkDraftUpdate: (updater: (current: BenchmarkRunPayload) => BenchmarkRunPayload) => void;
  onShowBenchmarkPickerChange: (open: boolean) => void;
  onInstallPackage: (strategyId: string) => Promise<void>;
}

/** "Select benchmark model": the shared launch dialog, writing the pick into the benchmark draft (moved out of BenchmarkRunTab). */
export function BenchmarkModelPicker({
  showBenchmarkPicker,
  system,
  threadModelOptions,
  benchmarkOption,
  benchmarkDraft,
  preview,
  installingPackage,
  installLogs,
  onInstallMtplx,
  installingMtplx,
  mtplxJob,
  tensorfold,
  isAppleSilicon,
  onBenchmarkModelKeyChange,
  onBenchmarkDraftChange,
  onBenchmarkDraftUpdate,
  onShowBenchmarkPickerChange,
  onInstallPackage,
}: BenchmarkModelPickerProps) {
  const { t } = useTranslation("common");
  const [benchmarkPickerSearch, setBenchmarkPickerSearch] = useState("");
  return (
    <ModelLaunchModal
      open={showBenchmarkPicker}
      title={t("panels.selectBenchmarkModel", { defaultValue: "Select benchmark model" })}
      confirmLabel={t("benchmarkTab.select", { defaultValue: "Select" })}
      selectedKey={benchmarkOption?.key ?? threadModelOptions[0]?.key ?? ""}
      collapseOnOpen={Boolean(benchmarkOption?.key)}
      search={benchmarkPickerSearch}
      options={threadModelOptions}
      settings={{
        contextTokens: benchmarkDraft.contextTokens,
        maxTokens: benchmarkDraft.maxTokens,
        temperature: benchmarkDraft.temperature,
        cacheBits: benchmarkDraft.cacheBits,
        fp16Layers: benchmarkDraft.fp16Layers,
        fusedAttention: benchmarkDraft.fusedAttention,
        cacheStrategy: benchmarkDraft.cacheStrategy,
        fitModelInMemory: benchmarkDraft.fitModelInMemory,
        speculativeDecoding: benchmarkDraft.speculativeDecoding,
        treeBudget: benchmarkDraft.treeBudget,
        kvBudget: benchmarkDraft.kvBudget,
        moeCpuLayers: benchmarkDraft.moeCpuLayers,
        moeCpuLayersFor: benchmarkDraft.moeCpuLayersFor,
        vision: benchmarkDraft.vision ?? false,
      }}
      preview={preview}
      availableMemoryGb={system.availableMemoryGb}
      totalMemoryGb={system.totalMemoryGb}
      gpuVramTotalGb={system.gpuVramTotalGb}
      availableCacheStrategies={system.availableCacheStrategies}
      dflashInfo={system.dflash}
      installingPackage={installingPackage}
      installLogs={installLogs}
      turboInstalled={Boolean(system.llamaServerTurboPath)}
      mtplxSystemInfo={system.mtplx}
      onInstallMtplx={onInstallMtplx}
      installingMtplx={installingMtplx}
      mtplxJob={mtplxJob}
      tensorfold={tensorfold}
      isAppleSilicon={isAppleSilicon}
      onSelectedKeyChange={(key) => {
        onBenchmarkModelKeyChange(key);
      }}
      onSearchChange={setBenchmarkPickerSearch}
      onSettingChange={(key, value) => {
        onBenchmarkDraftChange(key as keyof BenchmarkRunPayload, value as BenchmarkRunPayload[typeof key]);
      }}
      onConfirm={(selectedKey) => {
        onBenchmarkModelKeyChange(selectedKey);
        const option = threadModelOptions.find((o) => o.key === selectedKey);
        if (option) {
          onBenchmarkDraftUpdate((current) => ({
            ...current,
            modelRef: option.modelRef ?? option.model,
            modelName: option.label,
            source: option.source,
            backend: option.backend,
            path: option.path ?? undefined,
          }));
        }
        setBenchmarkPickerSearch("");
        onShowBenchmarkPickerChange(false);
      }}
      onClose={() => {
        setBenchmarkPickerSearch("");
        onShowBenchmarkPickerChange(false);
      }}
      onInstallPackage={(strategyId) => void onInstallPackage(strategyId)}
    />
  );
}
