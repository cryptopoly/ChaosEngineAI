import type { CSSProperties } from "react";
import { useTranslation } from "react-i18next";
import { CAPABILITY_META } from "../constants";
import { capabilityMeta, normalizeCapability } from "../utils";


interface CapabilityStripProps {
  capabilities: string[];
  max?: number;
}

/**
 * The abilities of a model family, in the family details dialog: one pill per ability in its accent colour, with
 * the same translated labels as the Models list.
 */
export function CapabilityStrip({ capabilities, max = 5 }: CapabilityStripProps) {
  const { t } = useTranslation("library");
  return (
    <div className="capability-strip">
      {capabilities.slice(0, max).map((capability) => {
        const id = normalizeCapability(capability);
        const meta = capabilityMeta(capability);
        const color = CAPABILITY_META[id]?.color;
        return (
          <span
            className="capability-icon"
            key={capability}
            title={t(`onlineModels.capability.title.${id}`, { defaultValue: meta.title })}
            style={color ? ({ borderColor: `${color}40`, color, "--cap-color": color } as CSSProperties) : undefined}
          >
            {t(`onlineModels.capability.short.${id}`, { defaultValue: meta.shortLabel })}
          </span>
        );
      })}
    </div>
  );
}
