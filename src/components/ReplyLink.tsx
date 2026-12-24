import { useState, type AnchorHTMLAttributes } from "react";
import { useTranslation } from "react-i18next";

/** An address that never leaves the app: one of its own files, or data the reply itself holds. */
function isOwnAddress(address: string): boolean {
  const here = typeof window === "undefined" ? "http://localhost/" : window.location.href;
  try {
    const [to, from] = [new URL(address, here), new URL(here)];
    return to.protocol === "data:" || to.protocol === "blob:" || (to.protocol === from.protocol && to.host === from.host);
  } catch {
    return false;
  }
}

/**
 * CHAT-03: a link in a reply opens in the person's browser. Opened here, the page would take the app's place, and its
 * window has no Back button. `_blank` does it on the desktop too: the opener plugin takes such a click over.
 */
export function ReplyLink({ href = "", children, node: _node, ...rest }: AnchorHTMLAttributes<HTMLAnchorElement> & { node?: unknown }) {
  if (href.startsWith("#")) return <a href={href} {...rest}>{children}</a>; // a footnote of the same reply
  if (!/^(https?:|mailto:|tel:)/i.test(href)) return <span title={href}>{children}</span>; // no place in a browser
  return <a href={href} {...rest} target="_blank" rel="noopener noreferrer">{children}</a>;
}

/**
 * CHAT-10: a picture from the web is fetched only when the person asks for it. Its address can carry words of the chat
 * to whoever is behind it, and a document or a web page can make a model write one.
 */
export function ReplyPicture({ src = "", alt = "", title }: { src?: string; alt?: string; title?: string }) {
  const { t } = useTranslation("chat");
  const [asked, setAsked] = useState<string | null>(null);
  if (asked === src || isOwnAddress(src)) return <img src={src} alt={alt} title={title} />;
  const host = /^(?:https?:)?\/\/(?:[^/?#]*@)?([^/?#]+)/i.exec(src)?.[1] ?? src;
  return (
    <span className="reply-picture">
      {alt ? <span>{alt}</span> : null}
      <button
        className="link-button"
        type="button"
        title={src}
        onClick={(event) => {
          event.preventDefault(); // the picture may stand in a link
          event.stopPropagation();
          setAsked(src);
        }}
      >
        {t("replyPicture.load", { defaultValue: "Load picture from {host}", host })}
      </button>
    </span>
  );
}
