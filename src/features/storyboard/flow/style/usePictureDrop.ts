/**
 * Pictures dropped or pasted on a Style or Cast card (WP3): each file is uploaded and added as a picture of your own
 * (an ``add_own_candidate`` op), as "Add a picture of your own" does. Text pasted into a field stays text.
 */
import { useState, type ClipboardEvent, type DragEvent } from "react";
import { uploadStoryboardPicture } from "../../../../api";
import { picturesFrom } from "../../pickerLogic";
import { errorText } from "../../../../utils/errorText";

export interface PictureDrop {
  over: boolean;
  problem: string | null;
  props: {
    onDragOver: (event: DragEvent) => void;
    onDragLeave: (event: DragEvent) => void;
    onDrop: (event: DragEvent) => void;
    onPaste: (event: ClipboardEvent) => void;
  };
}

/** ``add`` takes an upload handle and adds it (making the reference first when there is none). */
export function usePictureDrop(room: number, add: (source: string) => Promise<boolean>): PictureDrop {
  const [over, setOver] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);

  async function addFiles(files: File[]) {
    setProblem(null);
    try {
      for (const file of files) {
        const { handle } = await uploadStoryboardPicture(file);
        if (!(await add(handle))) return;
      }
    } catch (err) {
      setProblem(errorText(err));
    }
  }

  return {
    over,
    problem,
    props: {
      onDragOver(event) {
        if (room <= 0 || !Array.from(event.dataTransfer?.types ?? []).includes("Files")) return;
        event.preventDefault();
        event.stopPropagation();
        setOver(true);
      },
      onDragLeave(event) {
        if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setOver(false);
      },
      onDrop(event) {
        event.preventDefault();
        event.stopPropagation();
        setOver(false);
        const files = picturesFrom(event.dataTransfer?.files, room);
        if (files.length > 0) void addFiles(files);
      },
      onPaste(event) {
        if ((event.target as HTMLElement).matches?.("input, textarea")) return;
        const files = picturesFrom(event.clipboardData?.files, room);
        if (files.length === 0) return;
        event.preventDefault();
        void addFiles(files);
      },
    },
  };
}
