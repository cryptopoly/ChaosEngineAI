/** The rendered preview of the film: its file, and whether the project has changed since it was made. */
import { useEffect, useRef, useState } from "react";
import { fetchStoryboardFileBlobUrl } from "../../../api";
import type { StoryboardProject } from "../../../types";
import type { UseStoryboardRenderResult } from "../useStoryboardRender";
import { previewIsStale, readRenderedRevision, writeRenderedRevision } from "./mixerLogic";

const PREVIEW_FILE = "exports/preview.mp4";

export function useMixerPreview(project: StoryboardProject, render: UseStoryboardRenderResult) {
  const [url, setUrl] = useState<string | null>(null);
  const [revision, setRevision] = useState<number | null>(() => readRenderedRevision(project.id));
  const owned = useRef<string | null>(null);
  const startedRevision = useRef<number | null>(null);

  // The preview file: load it when a render finishes, and once on arrival if one is already there (the render
  // status says so; a project never rendered asks for nothing). A failed refetch keeps the preview already showing.
  // `hasPreview` is optional on the render result (test doubles leave it out): absent reads as "may be there".
  const missing = render.hasPreview !== undefined && render.hasPreview !== true && render.previewVersion === 0;
  useEffect(() => {
    if (missing) return;
    let cancelled = false;
    fetchStoryboardFileBlobUrl(project.id, PREVIEW_FILE)
      .then((next) => {
        if (cancelled) URL.revokeObjectURL(next);
        else setUrl(next);
      })
      .catch(() => {
        if (!cancelled && render.previewVersion === 0) setUrl(null);
      });
    return () => {
      cancelled = true;
    };
  }, [project.id, render.previewVersion, missing]);

  // This screen owns the blob URLs it made: one is released once the player has moved on from it.
  useEffect(() => {
    const before = owned.current;
    owned.current = url;
    if (before && before !== url) URL.revokeObjectURL(before);
  }, [url]);
  useEffect(
    () => () => {
      if (owned.current) URL.revokeObjectURL(owned.current);
    },
    [],
  );

  // The revision a preview shows is whatever the project was when that render started, noted only once it finished.
  useEffect(() => {
    if (render.previewVersion === 0 || startedRevision.current === null) return;
    setRevision(startedRevision.current);
    writeRenderedRevision(project.id, startedRevision.current);
    startedRevision.current = null;
  }, [project.id, render.previewVersion]);

  return {
    url,
    stale: url !== null && previewIsStale(revision, project.revision),
    /** A preview render of this revision has begun. */
    begun: (of: number) => {
      startedRevision.current = of;
    },
  };
}
