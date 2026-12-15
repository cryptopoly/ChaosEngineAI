/** The parts of Overview that only the shell keeps: the lead, the ready check, the format questions. */
import type { LeadReady } from "../../../../api/storyboardLead";
import type { LeadPause } from "../../lead/leadPause";
import type { LeadStatus } from "../../lead/leadStatus";
import type { UseLeadResult } from "../../lead/useLead";

export interface OverviewExtras {
  /** Changes when the header's Project settings asks for the models: the Models card comes into view. */
  settingsRequest?: number;
  /** The project lead (D0230): its setup, its ready rows with their fixes, and its conversation. */
  lead: UseLeadResult;
  leadStatus: LeadStatus;
  /** The owner works by hand: the lead says it is idle. */
  byHand: boolean;
  onByHand: () => void;
  /** The lead's Start is writing the shot list (kept by the shell). */
  leadWriting: boolean;
  onLeadWriting: (writing: boolean) => void;
  /** The ready check (the shell reads it, for the status line too), and the lead's pause with its fixes. */
  ready: LeadReady | null;
  pause: LeadPause | null;
  onUseSize: (resolution: string) => void;
  /** A change of shape or frame rate (asks first when shots would go out of date). */
  onFormat: (patch: { defaults: Record<string, unknown> }) => void;
  onReload: () => void;
}
