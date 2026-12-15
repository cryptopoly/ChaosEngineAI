/** The parts of Overview that only the shell keeps: the ready check and the format questions. */
import type { LeadReady } from "../../../../api/storyboardLead";

export interface OverviewExtras {
  /** Changes when the header's Project settings asks for the models: the Models card comes into view. */
  settingsRequest?: number;
  /** The ready check (the size fit and the models; the shell reads it, for "Do the rest" too). */
  ready: LeadReady | null;
  onUseSize: (resolution: string) => void;
  /** A change of shape or frame rate (asks first when shots would go out of date). */
  onFormat: (patch: { defaults: Record<string, unknown> }) => void;
}
