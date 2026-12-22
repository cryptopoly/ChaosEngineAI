import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { LibraryItem } from "../../../types";
import { LibraryScan, scanChanges, type LibraryScanProps } from "../LibraryScan";

const item = (path: string) => ({ name: path, path, format: "GGUF", sizeGb: 1 }) as unknown as LibraryItem;
const folder = (over: Partial<LibraryScanProps["folders"][number]> = {}) =>
  ({ id: "drive", label: "Drive", path: "/Volumes/Models", enabled: true, source: "user", exists: false, awayModelCount: 12, ...over }) as LibraryScanProps["folders"][number];
const render = (props: Partial<LibraryScanProps> = {}) =>
  renderToStaticMarkup(<LibraryScan library={[]} status="ready" folders={[]} onRescan={async () => undefined} {...props} />);

describe("Scan again (SC-9)", () => {
  it("is a button that waits while a scan runs, whoever started it", () => {
    expect(render()).toMatch(/<button[^>]*>Scan again<\/button>/);
    expect(render()).not.toContain("disabled");
    expect(render({ status: "scanning" })).toMatch(/<button[^>]*disabled=""[^>]*>Scanning\.\.\.<\/button>/);
  });

  it("names a folder that cannot be opened and how many models it held", () => {
    const markup = render({ folders: [folder()] });
    expect(markup).toContain("/Volumes/Models cannot be opened now");
    expect(markup).toContain("12");
    expect(render({ folders: [folder({ awayModelCount: 0 })] })).not.toContain("cannot be opened");
    expect(render({ folders: [folder({ awayModelCount: undefined })] })).not.toContain("cannot be opened");
    expect(render({ folders: [folder({ enabled: false })] })).not.toContain("cannot be opened");
  });

  it("counts what the scan added and what it did not find any more, downloads left out", () => {
    const before = new Set(["/m/a.gguf", "/m/b.gguf"]);
    expect(scanChanges(before, [item("/m/b.gguf"), item("/m/c.gguf"), item("/m/d.gguf"), item("download://x/y")]))
      .toEqual({ total: 3, added: 2, gone: 1 });
    expect(scanChanges(before, [item("/m/a.gguf"), item("/m/b.gguf")])).toEqual({ total: 2, added: 0, gone: 0 });
  });
});
