/**
 * The viewer while the project changes under it: a shot removed (by the lead, a batch or another window) shortens
 * the list it was opened with. Mounted without a DOM, so the dialog's focus hook and the translations are stand-ins.
 */
import { useState, type ReactElement } from "react";
import { describe, expect, it, vi } from "vitest";

vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (key: string, options?: { defaultValue?: string }) => options?.defaultValue ?? key }),
}));
vi.mock("../../../hooks/useDialogFocus", () => ({ useDialogFocus: () => undefined }));

import { MediaViewer, type ViewerItem } from "../MediaViewer";
import { mountHook } from "./hookRunner";

const all: ViewerItem[] = [
  { rel: "media/s1/still.png", kind: "still", label: "Shot 1" },
  { rel: "media/s2/still.png", kind: "still", label: "Shot 2" },
  { rel: "media/s3/still.png", kind: "still", label: "Shot 3" },
];

function open(start: number) {
  const onClose = vi.fn();
  const props = { items: all };
  let again: () => void = () => undefined;
  const mounted = mountHook(() => {
    const [, bump] = useState(0);
    again = () => bump((n) => n + 1);
    return MediaViewer({ projectId: "p", items: props.items, start, onClose }) as ReactElement | null;
  });
  const shows = () => (mounted.now ? (mounted.now.props.children.props["aria-label"] as string) : null);
  return { onClose, shows, async list(items: ViewerItem[]) { props.items = items; again(); await Promise.resolve(); } };
}

describe("the viewer when its list changes while it is open", () => {
  it("stays on the last picture when the one it showed is gone", async () => {
    const viewer = open(2);
    expect(viewer.shows()).toBe("Shot 3");
    await viewer.list(all.slice(0, 2));
    // It rendered nothing, while what opened it still held it open: the dialog's keys stayed caught with no dialog on screen.
    expect(viewer.shows()).toBe("Shot 2");
    expect(viewer.onClose).not.toHaveBeenCalled();
  });

  it("closes when nothing is left to show", async () => {
    const viewer = open(0);
    await viewer.list([]);
    expect(viewer.shows()).toBeNull();
    expect(viewer.onClose).toHaveBeenCalledTimes(1);
  });
});
