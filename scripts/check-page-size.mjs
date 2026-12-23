#!/usr/bin/env node
/**
 * Fail when the built page makes the window read more script or style than its limit before it can show anything.
 *
 *   npm run build && node scripts/check-page-size.mjs            # looks at dist/
 *   node scripts/check-page-size.mjs --dist <folder>
 *
 * Counted is what index.html itself loads: the first script with the parts it always needs, and the stylesheet. A
 * part that is loaded later, such as a language, is free. The bytes are those before compression: the app reads its
 * page from the disk, and what it costs is reading and running the script.
 */
import { readFileSync, statSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

// 1,081,529 and 374,174 bytes on 23 December 2026, with every tab in a file of its own. Room for new screens, but not for one more language (367,000).
const LIMITS = { script: 1_300_000, stylesheet: 470_000 };

const at = process.argv.indexOf("--dist");
const dist = at >= 0 ? process.argv[at + 1] : path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../dist");

const tags = readFileSync(path.join(dist, "index.html"), "utf8").match(/<(?:script|link)\b[^>]*>/g) ?? [];
const sizes = { script: 0, stylesheet: 0 };
for (const tag of tags) {
  const file = /\b(?:src|href)="\/?([^"]+\.(js|css))"/.exec(tag);
  if (file) sizes[file[2] === "js" ? "script" : "stylesheet"] += statSync(path.join(dist, file[1])).size;
}

let failed = false;
for (const [kind, limit] of Object.entries(LIMITS)) {
  const size = sizes[kind];
  const ok = size > 0 && size <= limit;
  failed ||= !ok;
  console.log(`${ok ? "ok  " : "FAIL"} first ${kind}: ${size.toLocaleString("en")} bytes, limit ${limit.toLocaleString("en")}`);
}
if (failed) {
  console.error("Load what a screen needs when it opens (import() or import.meta.glob), or say in LIMITS why the page must be larger.");
  process.exit(1);
}
