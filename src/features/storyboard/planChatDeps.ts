/** What the steps need from the app to name, offer or load the chat model (the writer). */
import type { ChatModelChoice } from "./PlanModelBar";

export interface PlanChatDeps {
  /** Installed chat models the user can load from here. */
  chatModels?: ChatModelChoice[];
  preferredChatModel?: string | null;
  /** The loaded chat model's name, from the workspace (changes when a load finishes). */
  loadedChatModel?: string | null;
  /** Whether the loaded chat model calls tools (null: unknown) and its context window. */
  loadedSupportsTools?: boolean | null;
  loadedContextTokens?: number | null;
  onLoadChatModel?: (key: string) => Promise<void>;
}
