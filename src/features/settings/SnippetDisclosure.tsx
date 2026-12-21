import { CopyButton } from "../../components/CopyButton";
import { Disclosure } from "../../components/Disclosure";
import { RevealSecretButton } from "../../components/RevealSecretButton";

interface SnippetDisclosureProps {
  id: string;
  title: string;
  /** The real snippet: what Copy puts on the clipboard. */
  text: string;
  /** What the screen shows (the snippet with its key masked until Reveal). */
  shown: string;
  /** Offer Reveal / Hide beside Copy (only where the snippet carries a key). */
  revealed?: boolean;
  onToggleReveal?: () => void;
}

/** One setup snippet in Settings > Integrations, closed until opened, with Reveal and Copy beside the text. */
export function SnippetDisclosure({ id, title, text, shown, revealed, onToggleReveal }: SnippetDisclosureProps) {
  return (
    <Disclosure id={id} title={title}>
      <div className="integration-card integration-card--flat">
        <div className="button-row integration-card-actions">
          {onToggleReveal ? <RevealSecretButton revealed={Boolean(revealed)} onToggle={onToggleReveal} /> : null}
          <CopyButton text={text} />
        </div>
        <pre className="integration-snippet">{shown}</pre>
      </div>
    </Disclosure>
  );
}
