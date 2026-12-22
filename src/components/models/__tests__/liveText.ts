const VOID = new Set(["input", "br", "hr", "img"]);

/** What a screen reader says by itself when it changes: the text of each live region in rendered HTML, outermost first. */
export function liveText(html: string): string[] {
  const open: { tag: string; region: number | null }[] = [];
  const regions: string[] = [];
  for (const [, close, tag, attributes, text] of html.matchAll(/<(\/?)([a-z0-9]+)([^>]*)>|([^<]+)/gi)) {
    if (text !== undefined) {
      const region = open.find((element) => element.region !== null)?.region;
      if (region != null) regions[region] += text;
    } else if (close) {
      open.pop();
    } else if (!VOID.has(tag) && !attributes.endsWith("/")) {
      const live = /role="(alert|status)"|aria-live="(polite|assertive)"/.test(attributes);
      open.push({ tag, region: live ? regions.push("") - 1 : null });
    }
  }
  return regions;
}
