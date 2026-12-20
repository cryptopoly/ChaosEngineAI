/** Whether one Compare slot's model fits with its launch settings, sized as the launch dialog sizes it (B1421).
 * Each slot loads on its own after the one before has unloaded, so every slot is measured against the whole machine. */
import type { LaunchPreferences } from "../../types";
import type { ChatModelOption } from "../../types/chat";
import { cardSplitFor, moeCpuLayersForLoad } from "../../components/MoeOffloadField";
import { getCacheFitStatus, usableCardGb } from "../../utils/cache";
import { useLaunchPreview } from "./CompareView";

export function CompareSlotFit({
  option,
  settings,
  totalMemoryGb,
  gpuVramTotalGb,
}: {
  option: ChatModelOption | null;
  settings: LaunchPreferences;
  totalMemoryGb: number;
  gpuVramTotalGb?: number | null;
}) {
  const preview = useLaunchPreview(option, settings);
  // No figures yet (or none for this model): no verdict rather than one from the weights alone.
  if (!option || preview.optimizedCacheGb <= 0 || totalMemoryGb <= 0) return null;
  const split = cardSplitFor(preview, moeCpuLayersForLoad(settings, option.modelRef));
  const fit = getCacheFitStatus(
    preview.optimizedCacheGb, option.sizeGb ?? preview.diskSizeGb, totalMemoryGb, preview.bits, gpuVramTotalGb,
    split?.gpuGb, split ? usableCardGb(preview) : null,
  );
  return <span className={`badge ${fit.className}`} title={fit.advice ?? undefined}>{fit.label}</span>;
}
