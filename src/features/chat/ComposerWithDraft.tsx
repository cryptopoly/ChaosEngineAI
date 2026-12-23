import { useCallback, useEffect, useMemo, useState } from "react";
import { ChatComposer, type ChatComposerProps } from "./ChatComposer";
import { useDraftText, type DraftText } from "./draftText";
import { matchSlashCommands, type SlashCommand, type SlashCommandContext } from "./slashCommands";

type FromDraft = "draftMessage" | "showSlashMenu" | "slashMatches" | "slashIndex" | "setSlashIndex" | "runSlashCommand";

export interface ComposerWithDraftProps extends Omit<ChatComposerProps, FromDraft> {
  draft: DraftText;
  slashContext: SlashCommandContext;
}

/** The composer with what follows from the typed text: the text itself and the slash-command menu. Of the Chat tab only
 * this renders while the person types (PF-7). */
export function ComposerWithDraft({ draft, slashContext, onDraftMessageChange, ...composer }: ComposerWithDraftProps) {
  const draftMessage = useDraftText(draft);
  const slashMatches = useMemo(
    () => matchSlashCommands(draftMessage, slashContext),
    [draftMessage, slashContext],
  );
  const [slashIndex, setSlashIndex] = useState(0);
  useEffect(() => {
    setSlashIndex((current) => (current >= slashMatches.length ? 0 : current));
  }, [slashMatches]);
  const runSlashCommand = useCallback((cmd: SlashCommand) => {
    const keepDraft = cmd.run(slashContext);
    if (!keepDraft) {
      onDraftMessageChange("");
    }
  }, [slashContext, onDraftMessageChange]);
  return (
    <ChatComposer
      {...composer}
      draftMessage={draftMessage}
      onDraftMessageChange={onDraftMessageChange}
      showSlashMenu={slashMatches.length > 0}
      slashMatches={slashMatches}
      slashIndex={slashIndex}
      setSlashIndex={setSlashIndex}
      runSlashCommand={runSlashCommand}
    />
  );
}
