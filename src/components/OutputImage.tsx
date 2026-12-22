/**
 * A saved picture on the screen. The outputs list carries an address (`/api/images/outputs/{id}/preview`), not the
 * picture, and the address needs the app's sign-in, which a plain `<img src>` cannot send. So the picture is fetched
 * when it comes near the screen, shown as an object URL, and let go when the component goes. A `data:` or `blob:`
 * picture is shown as it is.
 */
import { useEffect, useRef, useState, type RefObject } from "react";
import { useTranslation } from "react-i18next";
import { fetchImagePreviewBlobUrl, type ImagePreviewSize } from "../api";
import "./outputImage.css";

interface Shown {
  key: string;
  url: string | null;
  failed: boolean;
}

function useOutputImage(address: string, size: ImagePreviewSize, target: RefObject<Element | null> | null) {
  const remote = address.startsWith("/api/");
  const key = `${size} ${address}`;
  const [state, setState] = useState<Shown>({ key: "", url: null, failed: false });
  const settled = state.key === key;
  const [near, setNear] = useState(target === null);
  useEffect(() => {
    const el = target?.current;
    if (!el || settled || !remote) return undefined;
    if (typeof IntersectionObserver === "undefined") {
      setNear(true);
      return undefined;
    }
    // Follows the card both ways until its picture is there, so pictures scrolled past do not hold up the ones on screen.
    const seen = new IntersectionObserver((entries) => setNear(entries[entries.length - 1].isIntersecting), { rootMargin: "300px" });
    seen.observe(el);
    return () => seen.disconnect();
  }, [target, settled, remote]);
  useEffect(() => {
    if (!remote || !near || settled) return undefined;
    const stop = new AbortController();
    fetchImagePreviewBlobUrl(address, size, stop.signal)
      .then((url) => (stop.signal.aborted ? URL.revokeObjectURL(url) : setState({ key, url, failed: false })))
      .catch(() => (stop.signal.aborted ? undefined : setState({ key, url: null, failed: true })));
    return () => stop.abort();
  }, [address, size, key, remote, near, settled]);
  const made = state.url;
  useEffect(() => () => {
    if (made) URL.revokeObjectURL(made);
  }, [made]);
  if (!remote) return { url: address || null, failed: !address };
  return settled ? { url: state.url, failed: state.failed } : { url: null, failed: false };
}

export interface OutputImageProps {
  /** The picture's `previewUrl`. */
  src: string;
  alt: string;
  className?: string;
  /** The large view (the Studio's result, the run dialog): more pixels, and fetched at once. */
  large?: boolean;
  /** Say in words that a picture cannot be shown, where there is room for them. */
  explain?: boolean;
}

export function OutputImage({ src, alt, className = "", large = false, explain = large }: OutputImageProps) {
  const { t } = useTranslation("common");
  const holder = useRef<HTMLSpanElement>(null);
  const { url, failed } = useOutputImage(src, large ? 2048 : 640, large ? null : holder);
  const [broken, setBroken] = useState<string | null>(null);
  if (url && broken !== url) {
    return <img src={url} alt={alt} className={className || undefined} loading={large ? undefined : "lazy"} onError={() => setBroken(url)} />;
  }
  if (!failed && !url) return <span ref={holder} className={`output-image-wait ${className}`.trim()} aria-hidden="true" />;
  const reason = t("outputImage.failed", { defaultValue: "This picture could not be shown." });
  return (
    <span ref={holder} className={`output-image-failed ${className}`.trim()} role="img" aria-label={alt ? `${alt}. ${reason}` : reason} title={reason}>
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false">
        <path d="M4 5h16v14H4z" />
        <path d="M4 16l5-5 4 4 2-2 5 4" />
        <path d="M3 3l18 18" />
      </svg>
      {explain ? <span>{reason}</span> : null}
    </span>
  );
}
