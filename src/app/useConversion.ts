/** Models > Conversion: its two dialogs, the running conversion, and what its buttons do. */
import i18next from "i18next";
import { useState } from "react";
import { cancelConversion } from "../api";
import {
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
    handleConvertModel: () =>
      performConvertModel({ ...deps, setConversionStartedAt, setConversionError, setShowConversionModal }),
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
