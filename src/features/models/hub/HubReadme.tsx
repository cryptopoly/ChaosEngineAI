/**
 * A model card, which is text anyone can publish: markdown only, never raw
 * HTML, no pictures and nothing that loads by itself, and a link opens only
 * when it is clicked (in the system browser).
 */

import { useEffect } from "react";
import { useTranslation } from "react-i18next";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import type { HubReadme as Readme } from "../../../types";

export function readmeComponents(onOpenExternalUrl: (url: string) => void): Components {
  return {
    a: ({ href, children }) =>
      href && /^https?:\/\//i.test(href) ? (
        <button type="button" className="hub-readme__link" title={href} onClick={() => onOpenExternalUrl(href)}>
          {children}
        </button>
      ) : (
        <span>{children}</span>
      ),
    img: ({ alt }) => (alt ? <span className="muted-text">[{alt}]</span> : null),
  };
}

export function HubReadmeText({ markdown, onOpenExternalUrl }: { markdown: string; onOpenExternalUrl: (url: string) => void }) {
  return (
    <ReactMarkdown remarkPlugins={[remarkGfm]} skipHtml components={readmeComponents(onOpenExternalUrl)}>
      {markdown}
    </ReactMarkdown>
  );
}

export function HubReadmePanel({
  repo,
  readme,
  onLoad,
  onOpenExternalUrl,
}: {
  repo: string;
  readme: Readme | null | undefined;
  onLoad: (repo: string) => void;
  onOpenExternalUrl: (url: string) => void;
}) {
  const { t } = useTranslation("library");
  useEffect(() => {
    if (readme === undefined) onLoad(repo);
  }, [repo, readme, onLoad]);

  if (!readme) return <p className="muted-text">{t("models.hub.readme.loading", { defaultValue: "Loading the model card..." })}</p>;
  if (readme.error) {
    return (
      <div className="callout quiet">
        <p>{readme.error.message}</p>
        <button type="button" className="secondary-button" onClick={() => onLoad(repo)}>
          {t("models.hub.retry", { defaultValue: "Try again" })}
        </button>
      </div>
    );
  }
  if (!readme.markdown) return <p className="muted-text">{t("models.hub.readme.none", { defaultValue: "This repository has no model card." })}</p>;
  return (
    <div className="hub-readme">
      <HubReadmeText markdown={readme.markdown} onOpenExternalUrl={onOpenExternalUrl} />
      {readme.truncated ? (
        <p className="muted-text">{t("models.hub.readme.truncated", { defaultValue: "The model card is longer; the rest is on Hugging Face." })}</p>
      ) : null}
    </div>
  );
}
