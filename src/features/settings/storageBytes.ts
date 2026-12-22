// Formats bytes as GB/MB/KB — same units we use everywhere else. Unlike
// ``fmtBytes`` in DiagnosticsPanel this one returns a friendlier "—" for
// missing values so the panel's stat rows always have something to render.
export function fmtBytes(value: number | null | undefined): string {
  if (typeof value !== "number" || !Number.isFinite(value) || value <= 0) return "—";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let size = value;
  let unit = 0;
  while (size >= 1024 && unit < units.length - 1) {
    size /= 1024;
    unit += 1;
  }
  return `${size.toFixed(unit === 0 ? 0 : 2)} ${units[unit]}`;
}
