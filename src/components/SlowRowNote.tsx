/**
 * D-44: the reason a video row is slow on this computer, with a pointer to the faster row. No timing and no
 * machine name is shown. The caller decides whether it applies (``slowRowInfo``); this only renders.
 */
import { useTranslation } from "react-i18next";
import type { SlowRowInfo } from "../utils/slowRows";

type TFn = (key: string, options: Record<string, unknown>) => string;

/** One sentence: why it is slow, then the faster alternative. */
export function useSlowRowText(info: SlowRowInfo, alternativeName: string | null): string {
  const { t } = useTranslation("studio");
  const tf = t as unknown as TFn;
  const reason =
    info.reason === "pytorch-apple-gpu"
      ? tf("slowRow.reason.pytorchAppleGpu", { defaultValue: "Runs through PyTorch on the Apple GPU." })
      : info.reason === "bf16-full-size"
        ? tf("slowRow.reason.bf16FullSize", { defaultValue: "Runs the full-size bf16 weights, which press hard on memory." })
        : info.reason === "no-gpu-cpu"
          ? tf("slowRow.reason.noGpuCpu", { defaultValue: "No NVIDIA GPU found, so it runs on the CPU." })
          : "";
  const alternative = alternativeName
    ? tf("slowRow.alternative", { defaultValue: "Faster here: {name}.", name: alternativeName })
    : "";
  return [reason, alternative].filter(Boolean).join(" ");
}

/** Note in a Models row's expanded detail or above Generate in Video Studio. */
export function SlowRowNote({ info, alternativeName }: { info: SlowRowInfo; alternativeName: string | null }) {
  const text = useSlowRowText(info, alternativeName);
  if (!text) return null;
  return (
    <p className="muted-text" role="note" data-testid="slow-row-note">
      {text}
    </p>
  );
}
