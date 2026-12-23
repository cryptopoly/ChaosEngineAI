/**
 * What went wrong as the app or the model's runtime said it (ST-9), under the run card's sentence: one line. One too
 * long for the card opens on a click.
 */
import { useEffect, useRef, useState } from "react";

export function RunDetails({ text }: { text: string }) {
  const line = useRef<HTMLElement | null>(null);
  const [long, setLong] = useState(false);
  useEffect(() => {
    const measure = () => {
      const el = line.current;
      if (el && !el.closest("details[open]")) setLong(el.scrollWidth > el.clientWidth);
    };
    measure();
    window.addEventListener("resize", measure);
    return () => window.removeEventListener("resize", measure);
  }, [text]);
  return long ? (
    <details className="muted-text lead-status__details" data-testid="run-details">
      <summary ref={line}>{text}</summary>
    </details>
  ) : (
    <p className="muted-text lead-status__details" data-testid="run-details" ref={(el) => { line.current = el; }}>{text}</p>
  );
}
