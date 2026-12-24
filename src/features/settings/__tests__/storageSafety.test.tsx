import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { DataNotice, ModelMoveJobState } from "../../../api/admin";
import { noticesToShow } from "../../../app/DataNoticesDialog";
import { DataNoticeText } from "../dataNotices";
import { DataFolderPanel } from "../DataFolderPanel";
import { folderExample } from "../folderExample";
import { ModelMoveStatus, isMoveActive } from "../ModelMoveStatus";

// BC-04, BC-05, BC-10, BC-13: what the user reads about their own files.

const JOB: ModelMoveJobState = {
  id: "m1", phase: "copying", message: "raw backend text", sourcePath: "/old/hub", destinationPath: "/new/hub",
  bytesTotal: 2 * 1024 ** 3, bytesCopied: 1024 ** 3, percent: 50, filesTotal: 4, filesCopied: 2, currentEntry: "models--a--b",
  error: null, errorCode: null, deleteSource: true, leftBehind: [], notMoved: [], startedAt: 1, finishedAt: 0, done: false,
};

const move = (job: Partial<ModelMoveJobState>) =>
  renderToStaticMarkup(<ModelMoveStatus job={{ ...JOB, ...job }} onJob={vi.fn()} onRestartServer={vi.fn()} busyAction={null} />);

describe("The model move", () => {
  it("can be cancelled until the new path is saved, not after", () => {
    for (const phase of ["preflight", "copying", "verifying"] as const) expect(move({ phase })).toContain(">Cancel<");
    for (const phase of ["saving", "cleanup", "done", "cancelled", "error"] as const) expect(move({ phase })).not.toContain(">Cancel<");
    expect(isMoveActive({ ...JOB, phase: "cleanup" })).toBe(true);
    expect(isMoveActive({ ...JOB, phase: "cancelled" })).toBe(false);
  });

  it("says what became of the old copies", () => {
    expect(move({ phase: "done" })).toContain("The old copies in /old/hub were deleted.");
    expect(move({ phase: "done", deleteSource: false })).toContain("The old copies are still in /old/hub.");
    const left = move({ phase: "done", leftBehind: Array.from({ length: 12 }, (_, i) => `models--x--${i}`) });
    expect(left).toContain("except for these in /old/hub");
    expect(left).toContain("models--x--9<");
    expect(left).not.toContain("models--x--10<");
    expect(left).toContain("and 2 more");
  });

  it("names the user's own files that stayed in the old folder", () => {
    expect(move({ phase: "done" })).not.toContain("not Hugging Face downloads");
    const html = move({ phase: "done", notMoved: ["holiday photos", ...Array.from({ length: 10 }, (_, i) => `f${i}`)] });
    expect(html).toContain("They are still in /old/hub");
    expect(html).toContain("holiday photos<");
    expect(html).toContain("and 1 more");
  });

  it("says that nothing was deleted after a failure or a cancel, with the reason", () => {
    expect(move({ phase: "cancelled" })).toContain("Nothing was deleted");
    const full = move({ phase: "error", errorCode: "noSpace", error: "The new drive has 1.0 GB free" });
    expect(full).toContain("Nothing was deleted");
    expect(full).toContain("not enough free space");
    expect(full).toContain("The new drive has 1.0 GB free");
    expect(move({ phase: "error", errorCode: "changed" })).toContain("changed while they were being copied");
    expect(move({ phase: "error", errorCode: "conflict" })).toContain("other versions of these models");
    expect(move({ phase: "error", errorCode: "noLinks" })).toContain("cannot hold the links");
  });
});

const NOTICES: DataNotice[] = [
  { id: "u1", kind: "unreadable", file: "chat-sessions.json", path: "/data/chat-sessions.unreadable-1.json" },
  { id: "b1", kind: "busy", file: "settings.json", path: "/data/settings.json" },
  { id: "m1", kind: "missingFolder", path: "/Volumes/gone" },
  { id: "n1", kind: "missingModelFolder", path: "/Volumes/models" },
  { id: "f1", kind: "unfinishedMove", path: "/old" },
  { id: "o1", kind: "oldModels", path: "/old/hub" },
  { id: "c1", kind: "manyChats", count: 1200 },
];

describe("Notices about the user's files", () => {
  it("name the file and where it is", () => {
    const html = NOTICES.map((notice) => renderToStaticMarkup(<DataNoticeText notice={notice} />)).join("");
    expect(html).toContain("The file with your chats is damaged");
    expect(html).toContain("/data/chat-sessions.unreadable-1.json");
    expect(html).toContain("The file with your settings is in use");
    expect(html).toContain("/Volumes/gone");
    expect(html).toContain("Your model folder cannot be opened");
    expect(html).toContain("/Volumes/models");
    expect(html).toContain("the app was closed while it deleted the old copies");
    expect(html).toContain("/old/hub");
    expect(html).toContain("You have 1,200 chats");
  });

  it("open a window at the start only for data that is not shown, a kept damaged file only once", () => {
    expect(noticesToShow(NOTICES, []).map((n) => n.id)).toEqual(["u1", "b1", "m1", "n1", "f1", "o1"]);
    expect(noticesToShow(NOTICES, ["u1", "b1", "m1", "o1"]).map((n) => n.id)).toEqual(["b1", "m1", "n1", "f1"]);
  });
});

describe("The data folder panel", () => {
  const panel = (nextBringsChats: boolean) => renderToStaticMarkup(
    <DataFolderPanel
      fallbackPath="~/.chaosengine"
      storage={{ dataFolder: { path: "/old", isDefault: false, nextPath: "/new", nextBringsChats }, notices: NOTICES }}
      onRefresh={vi.fn()} onPickFolder={vi.fn()} onRestartServer={vi.fn()} busyAction={null}
    />,
  );

  it("says what happens to chats written before the restart, and offers to stay", () => {
    expect(panel(true)).toContain("Chats and changes you make until then are brought over");
    expect(panel(false)).toContain("Chats you write until then stay in /old");
    expect(panel(true)).toContain("Stay in the current folder");
    expect(panel(true)).toContain("You have 1,200 chats");
    expect(panel(true)).not.toContain("Your model folder cannot be opened"); // Model storage says it
  });
});

describe("Example folders (SC-20)", () => {
  it("fit the computer", () => {
    expect(["Windows", "Darwin", "Linux", undefined].map((os) => folderExample(os, "hf", true)))
      .toEqual(["D:\\hf", "/Volumes/AI/hf", "/mnt/ai/hf", "~/hf"]);
    expect(["Windows", "Darwin", "Linux"].map((os) => folderExample(os, "AI_Models"))).toEqual(["D:\\AI_Models", "~/AI_Models", "~/AI_Models"]);
  });
});
