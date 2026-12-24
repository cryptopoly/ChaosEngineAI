import { describe, expect, it, vi } from "vitest";
import { buildDeleteConfirmMessage, confirmAndDelete, confirmAndDeleteDownload } from "../deleteConfirm";

const single = {
  name: "FLUX.1 Schnell",
  repo: "black-forest-labs/FLUX.1-schnell",
  localPath: "/Users/me/.cache/huggingface/hub/models--black-forest-labs--FLUX.1-schnell",
  deleteTarget: "black-forest-labs/FLUX.1-schnell",
  shared: null,
};

describe("buildDeleteConfirmMessage", () => {
  it("names the model and what leaves the disk", () => {
    const message = buildDeleteConfirmMessage(single);
    expect(message).toContain('Delete the files of "FLUX.1 Schnell"?');
    expect(message).toContain(single.localPath);
    expect(message).toContain("cannot be undone");
    expect(message).not.toContain("same download");
  });

  it("falls back to the delete target when there is no local path", () => {
    expect(buildDeleteConfirmMessage({ ...single, localPath: null })).toContain("black-forest-labs/FLUX.1-schnell");
  });

  it("names the one file of a model that has its own in a repo with other models", () => {
    const own = { ...single, downloadFile: "q4.gguf" };
    expect(buildDeleteConfirmMessage(own)).toContain(`This removes ${single.localPath}/q4.gguf from disk.`);
    expect(buildDeleteConfirmMessage({ ...own, localPath: "C:\\hub\\abc" })).toContain("This removes C:\\hub\\abc\\q4.gguf from disk.");
    expect(buildDeleteConfirmMessage({ ...own, localPath: null })).toContain(`This removes ${single.repo}/q4.gguf from disk.`);
  });

  it("names every sibling that shares the download", () => {
    const message = buildDeleteConfirmMessage({
      ...single,
      shared: { count: 2, key: single.repo, siblingNames: ["FLUX.1 Schnell · mflux", "FLUX.1 Schnell · Nunchaku"] },
    });
    expect(message).toContain("2 other models use the same download and will be removed too");
    expect(message).toContain("• FLUX.1 Schnell · mflux");
    expect(message).toContain("• FLUX.1 Schnell · Nunchaku");
  });

  it("uses the singular for one sibling and summarises a long list", () => {
    expect(
      buildDeleteConfirmMessage({ ...single, shared: { count: 1, key: single.repo, siblingNames: ["Other"] } }),
    ).toContain("1 other model uses the same download");
    const many = Array.from({ length: 9 }, (_, index) => `Variant ${index + 1}`);
    const message = buildDeleteConfirmMessage({ ...single, shared: { count: 9, key: single.repo, siblingNames: many } });
    expect(message).toContain("• Variant 6");
    expect(message).not.toContain("• Variant 7");
    expect(message).toContain("and 3 more");
  });
});

describe("confirmAndDelete", () => {
  it("deletes nothing when the user says no", async () => {
    const onDelete = vi.fn();
    const confirm = vi.fn(() => false);
    expect(await confirmAndDelete(single, onDelete, confirm)).toBe(false);
    expect(confirm).toHaveBeenCalledOnce();
    expect(onDelete).not.toHaveBeenCalled();
  });

  it("deletes the entry's target on a yes, from an async answer too", async () => {
    const onDelete = vi.fn();
    expect(await confirmAndDelete(single, onDelete, () => Promise.resolve(true))).toBe(true);
    expect(onDelete).toHaveBeenCalledWith("black-forest-labs/FLUX.1-schnell");
  });

  it("asks through the app's own dialog by default, never window.confirm", async () => {
    const confirm = vi.fn(() => true);
    vi.stubGlobal("window", { confirm });
    try {
      const onDelete = vi.fn();
      // No dialog host is mounted here, so the in-app ask answers no.
      expect(await confirmAndDelete(single, onDelete)).toBe(false);
      expect(confirm).not.toHaveBeenCalled();
      expect(onDelete).not.toHaveBeenCalled();
    } finally {
      vi.unstubAllGlobals();
    }
  });
});

describe("confirmAndDeleteDownload", () => {
  it("asks before more than 1 GB of a download goes, with the size", async () => {
    const onDelete = vi.fn();
    const confirm = vi.fn((_message: string) => false);
    expect(await confirmAndDeleteDownload("Tiny Chat Q8_0", 12.34, onDelete, confirm)).toBe(false);
    expect(confirm.mock.calls[0][0]).toContain('Delete the unfinished download of "Tiny Chat Q8_0"?');
    expect(confirm.mock.calls[0][0]).toContain("12.3 GB of it is on disk.");
    expect(onDelete).not.toHaveBeenCalled();
    expect(await confirmAndDeleteDownload("Tiny Chat Q8_0", 12.34, onDelete, () => true)).toBe(true);
    expect(onDelete).toHaveBeenCalledOnce();
  });

  it.each([0, 0.4, 1, null, undefined])("deletes %s GB at once", async (downloadedGb) => {
    const onDelete = vi.fn();
    const confirm = vi.fn(() => false);
    expect(await confirmAndDeleteDownload("Tiny", downloadedGb, onDelete, confirm)).toBe(true);
    expect(confirm).not.toHaveBeenCalled();
    expect(onDelete).toHaveBeenCalledOnce();
  });
});
