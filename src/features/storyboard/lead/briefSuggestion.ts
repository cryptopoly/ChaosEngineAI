/**
 * A brief to offer for a project that has none (D0230): an old Studio chat's first message, kept when its banner
 * opens the project. Nothing is saved until the owner presses Save on Overview. In memory only.
 */
const suggestions = new Map<string, string>();

export function suggestBrief(projectId: string | null | undefined, text: string | null | undefined): void {
  const brief = text?.trim();
  if (projectId && brief) suggestions.set(projectId, brief.slice(0, 4000));
}

export function suggestedBrief(projectId: string): string {
  return suggestions.get(projectId) ?? "";
}

/** The first thing the person typed in a thread (the app's own steps are left out). */
export function firstOwnMessage(messages: ReadonlyArray<{ role: string; text: string; keepGoing?: unknown }> | null | undefined): string {
  return messages?.find((message) => message.role === "user" && !message.keepGoing && message.text.trim())?.text.trim() ?? "";
}
