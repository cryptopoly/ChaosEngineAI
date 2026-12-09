import type { MouseEvent } from "react";
import { describe, expect, it, vi } from "vitest";
import { backdropDismiss } from "../backdropDismiss";

// Stand-ins for the overlay and the elements inside the dialog. A browser
// dispatches the click on the nearest element holding both the press and the
// release, so a drag from a slider in the dialog to outside it clicks the
// overlay itself: target and currentTarget are the overlay.
const overlay = { name: "overlay" };
const slider = { name: "slider" };

function event(target: object, currentTarget: object = overlay) {
  return { target, currentTarget } as unknown as MouseEvent<HTMLElement>;
}

describe("backdropDismiss", () => {
  it("closes when the press and the release are both on the backdrop", () => {
    const onClose = vi.fn();
    const props = backdropDismiss(onClose);
    props.onMouseDown(event(overlay));
    props.onClick(event(overlay));
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("stays open when a press inside the dialog is released over the backdrop", () => {
    const onClose = vi.fn();
    const props = backdropDismiss(onClose);
    props.onMouseDown(event(slider));
    props.onClick(event(overlay));
    expect(onClose).not.toHaveBeenCalled();
  });

  it("does not remember an inside press for the next backdrop click", () => {
    const onClose = vi.fn();
    const props = backdropDismiss(onClose);
    props.onMouseDown(event(slider));
    props.onClick(event(overlay));
    props.onClick(event(overlay));
    expect(onClose).not.toHaveBeenCalled();
  });

  it("stays open for a press and click inside the dialog", () => {
    const onClose = vi.fn();
    const props = backdropDismiss(onClose);
    props.onMouseDown(event(slider));
    props.onClick(event(slider));
    expect(onClose).not.toHaveBeenCalled();
  });

  it("closes on a fresh backdrop click after an aborted drag", () => {
    const onClose = vi.fn();
    const props = backdropDismiss(onClose);
    props.onMouseDown(event(slider));
    props.onClick(event(overlay));
    props.onMouseDown(event(overlay));
    props.onClick(event(overlay));
    expect(onClose).toHaveBeenCalledTimes(1);
  });
});
