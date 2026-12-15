/** The step flow's screens, one file per step (schema 4); the shell picks one by the open step. */
import type { ComponentType } from "react";
import type { ProjectTabId } from "../projectRoute";
import { CastStep } from "./CastStep";
import { ClipsStep } from "./ClipsStep";
import { ExportStep } from "./ExportStep";
import { OverviewStep } from "./OverviewStep";
import { PicturesStep } from "./PicturesStep";
import { ShotsStep } from "./ShotsStep";
import type { FlowStepProps } from "./stepProps";
import { StyleStep } from "./StyleStep";
import { TimelineStep } from "./TimelineStep";

export type { FlowStepProps } from "./stepProps";

/** The screen of each step. The Board and the Editor are views the shell renders itself. */
export const FLOW_STEP_SCREENS: Partial<Record<ProjectTabId, ComponentType<FlowStepProps>>> = {
  overview: OverviewStep,
  style: StyleStep,
  cast: CastStep,
  shots: ShotsStep,
  pictures: PicturesStep,
  clips: ClipsStep,
  timeline: TimelineStep,
  export: ExportStep,
};
