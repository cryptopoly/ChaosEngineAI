import { createContext } from "react";

/** Which of a row's ``cells`` the table shows in the expanded row instead of as columns (D0179).
 * ``ModelsPage`` provides it; ``ModelCard`` reads it. Outside a table there is none and a card shows every cell. */
export interface ModelsTableLayout {
  detailCells: ReadonlyArray<{ index: number; label: string }>;
}

export const ModelsTableContext = createContext<ModelsTableLayout | null>(null);
