/** Models > Conversion: its two dialogs, the running conversion, and what its buttons do. */
import i18next from "i18next";
import { useRef, useState } from "react";
import { cancelConversion } from "../api";
import {
  followRunningConversion,
  performConvertModel,
  pickConversionOutputDir,
  prepareCatalogConversion,
  prepareLibraryConversion,
} from "../features/app/conversionActions";
import type { LibraryItem, ModelVariant } from "../types";

type ConvertDeps = Parameters<typeof performConvertModel>[0];
type OwnState = "setConversionStartedAt" | "setConversionError" | "setShowConversionModal";

export function useConversion(
  deps: Omit<ConvertDeps, OwnState>
    & Parameters<typeof prepareCatalogConversion>[1]
    & Parameters<typeof pickConversionOutputDir>[0],
) {
  const following = useRef(false);
  // The backend keeps the last result. This window takes it once: it does not come back after Clear.
  const hadResult = useRef(false);
  const [showConversionPicker, setShowConversionPicker] = useState(false);
  const [showConversionModal, setShowConversionModal] = useState(false);
  const [conversionError, setConversionError] = useState<string | null>(null);
  const [conversionStartedAt, setConversionStartedAt] = useState<number | null>(null);

  return {
    showConversionPicker, setShowConversionPicker,
    showConversionModal, setShowConversionModal,
    conversionError, conversionStartedAt,
    prepareCatalogConversion: (model: ModelVariant) => prepareCatalogConversion(model, deps),
    prepareLibraryConversion: (item: LibraryItem, resolvedPath?: string) => prepareLibraryConversion(item, resolvedPath, deps),
    handleConvertModel: () => {
      hadResult.current = true;
      return performConvertModel({ ...deps, setConversionStartedAt, setConversionError, setShowConversionModal });
    },
    /** For the page as it opens: nothing happens when this window follows a conversion already. */
    showRunningConversion: async () => {
      if (following.current || conversionStartedAt !== null) return;
      following.current = true;
      try {
        await followRunningConversion({ ...deps, showFinished: !hadResult.current, setConversionStartedAt, setConversionError, setShowConversionModal });
      } finally {
        hadResult.current = true;
        following.current = false;
      }
    },
    handleCancelConversion: async () => {
      deps.setError(null);
      try {
        await cancelConversion();
      } catch (err) {
        deps.setError(err instanceof Error ? err.message : i18next.t("common:actionErrors.conversionCancel", { defaultValue: "Could not cancel the conversion." }));
      }
    },
    handlePickConversionOutputDir: () => pickConversionOutputDir(deps),
  };
}
