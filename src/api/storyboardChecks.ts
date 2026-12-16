/**
 * Shot list checks client (B1488): `GET .../shot-checks` reads what to change in the shot list before anything
 * renders (`backend_service/storyboard/shot_checks.py`). Warnings only; nothing is written. A note's fix is applied
 * as an ordinary op (`set_lengths`, `edit_shot`) or offered by the writer (`plan/rework` with the note's ask).
 */
import { request } from "./storyboard";

export type ShotCheckCode = "equal-run" | "same-size" | "long" | "text" | "fight" | "hand-over";
export type ShotSize = "extreme-close" | "medium-close" | "close" | "over-shoulder" | "insert" | "medium" | "full" | "wide";

export type ShotCheckFix =
  | { kind: "lengths"; seconds: Record<string, number> }
  | { kind: "edit"; shotId: string; stillPrompt: string }
  | { kind: "rewrite"; shotId: string; ask: string };

export interface ShotCheckNote {
  /** `code:shot id`: what "Keep as is" stores in `flow.checksKept`. */
  key: string;
  code: ShotCheckCode;
  /** The shot the note sits on. */
  at: string;
  shotIds: string[];
  fix: ShotCheckFix | null;
  kept?: boolean;
  seconds?: number;
  count?: number;
  limit?: number;
  speech?: boolean;
  size?: ShotSize;
  newSize?: ShotSize;
  /** Same size: the character ids in both shots. */
  cast?: string[];
  /** Text, fight, hand-over: the words that set it off. */
  words?: string[];
}

export interface ShotChecks {
  revision: number;
  notes: ShotCheckNote[];
  limits: { seconds: number; speechSeconds: number };
}

export async function getShotChecks(projectId: string): Promise<ShotChecks> {
  return await request("GET", `/api/storyboard/projects/${encodeURIComponent(projectId)}/shot-checks`);
}
