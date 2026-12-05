/**
 * One screen anatomy for every Studio: header, inputs, preset row,
 * estimate, Options and Expert disclosures, results. The shell only lays
 * the slots out and remembers which disclosures the user left open
 * (per `studioId`); what goes in each slot belongs to the Studio.
 *
 * `layout="split"` (D0173) puts the form in a column on the left with the
 * estimate pinned as its footer and the results on the right; when the
 * shell is narrow the results go under the form. The default stays one
 * column with the estimate above the disclosures.
 */
import type { ReactNode } from "react";
import { DisclosureMemoryContext, useDisclosureMemory } from "./studioDisclosureMemory";
import "./studio/studio.css";

export type StudioLayout = "stack" | "split";

export interface StudioShellProps {
  studioId: string;
  layout?: StudioLayout;
  header: ReactNode;
  inputs: ReactNode;
  presets?: ReactNode;
  estimate?: ReactNode;
  options?: ReactNode;
  expert?: ReactNode;
  results?: ReactNode;
}

export function StudioShell({ studioId, layout = "stack", header, inputs, presets, estimate, options, expert, results }: StudioShellProps) {
  const memory = useDisclosureMemory(studioId);
  const headerNode = <header className="studio-shell__header">{header}</header>;
  const inputsNode = <div className="studio-shell__inputs">{inputs}</div>;
  const presetsNode = presets ? <div className="studio-shell__presets">{presets}</div> : null;
  const estimateNode = estimate ? <div className="studio-shell__estimate">{estimate}</div> : null;
  const optionsNode =
    options || expert ? (
      <div className="studio-shell__options">
        {options}
        {expert}
      </div>
    ) : null;
  const resultsNode = results ? <div className="studio-shell__results">{results}</div> : null;

  return (
    <DisclosureMemoryContext.Provider value={memory}>
      {layout === "split" ? (
        <div className="studio-shell studio-shell--split" data-studio={studioId}>
          <div className="studio-shell__columns">
            <div className="studio-shell__form">
              <div className="studio-shell__form-body">
                {headerNode}
                {inputsNode}
                {presetsNode}
                {optionsNode}
              </div>
              {estimateNode}
            </div>
            {resultsNode}
          </div>
        </div>
      ) : (
        <div className="studio-shell" data-studio={studioId}>
          {headerNode}
          {inputsNode}
          {presetsNode}
          {estimateNode}
          {optionsNode}
          {resultsNode}
        </div>
      )}
    </DisclosureMemoryContext.Provider>
  );
}
