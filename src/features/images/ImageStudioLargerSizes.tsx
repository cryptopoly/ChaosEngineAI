/** Sizes the memory check puts at danger level (D0174): offered once, under More options, with the reason. */
import { useTranslation } from "react-i18next";
import type { SizeOffer } from "./imageStudioSizes";

interface ImageStudioLargerSizesProps {
  sizes: SizeOffer[];
  activeId: string | null;
  onSizeChange: (width: number, height: number) => void;
}

export function ImageStudioLargerSizes({ sizes, activeId, onSizeChange }: ImageStudioLargerSizesProps) {
  const { t } = useTranslation("studio");
  if (sizes.length === 0) return null;
  return (
    <div className="control-stack" data-group="larger-sizes">
      <span className="eyebrow">
        {t("imageStudio.sizes.largerTitle", { defaultValue: "Larger sizes (more memory than this computer has)" })}
      </span>
      <div className="image-studio__segments">
        {sizes.map((offer) => (
          <button
            key={offer.id}
            className={activeId === offer.id ? "segment active" : "segment"}
            type="button"
            aria-pressed={activeId === offer.id}
            data-size={offer.id}
            title={`${offer.width} x ${offer.height}`}
            onClick={() => onSizeChange(offer.width, offer.height)}
          >
            {offer.label}
          </button>
        ))}
      </div>
    </div>
  );
}
