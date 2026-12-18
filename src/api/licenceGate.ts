/**
 * Licence statements for territory-limited models (D-76, D0099): which models exist, whether the user confirmed and
 * with which statement (territory, or MiniMax's written authorisation), confirm and withdraw. Confirm and withdraw
 * are accepted only from this window; the backend refuses agents.
 */

import { fetchJson, postJson } from "./index";

export interface TerritoryModel {
  key: string;
  name: string;
  kinds: string[];
  excludedTerritories: string[];
  licenceName: string;
  licenceUrl: string;
  liveLicenceUrl?: string;
  summaryLines: string[];
  /** The territory statement. */
  confirmSentence: string;
  /** The other statement: the user holds MiniMax's written authorisation. */
  authorisationSentence?: string;
  note: string;
  confirmed: boolean;
  confirmedAt: string | null;
  /** Which statement the user confirmed. */
  statement?: "territory" | "authorisation" | null;
}

export interface LicenceGateStatus {
  models: TerritoryModel[];
}

export async function getLicenceGate(): Promise<LicenceGateStatus> {
  return await fetchJson<LicenceGateStatus>("/api/licence-gate");
}

export async function confirmLicenceGate(key: string, sentence: string): Promise<LicenceGateStatus> {
  return await postJson<LicenceGateStatus>("/api/licence-gate/confirm", { key, confirmed: true, sentence });
}

export async function withdrawLicenceGate(key: string): Promise<LicenceGateStatus> {
  return await postJson<LicenceGateStatus>("/api/licence-gate/withdraw", { key });
}
