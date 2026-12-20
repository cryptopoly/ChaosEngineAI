/**
 * How shots use the film's style (S15), under the Style group of the Cast tab: as reference pictures when the still
 * model takes them (else as words), always as words, or not at all. One `set_brand` op per change, so Undo works.
 */
import { useTranslation } from "react-i18next";
import type { StoryboardProject, StoryboardStyleUse } from "../../types";
import { brandOf } from "./planLogic";
import type { UseStoryboardResult } from "./useStoryboard";
import "./plan.css";

const STYLE_USES: StoryboardStyleUse[] = ["auto", "words", "off"];

export function StyleUseField({ story, project }: { story: UseStoryboardResult; project: StoryboardProject }) {
  const { t } = useTranslation("studio");
  const current = brandOf(project).styleUse;
  const labels: Record<StoryboardStyleUse, { title: string; body: string }> = {
    auto: {
      title: t("board.style.use.auto", { defaultValue: "Automatic" }),
      body: t("board.style.use.autoBody", { defaultValue: "As reference pictures when the still model takes them, until a cast member has a picture; otherwise as words in the prompt." }),
    },
    words: {
      title: t("board.style.use.words", { defaultValue: "Always as words" }),
      body: t("board.style.use.wordsBody", { defaultValue: "The look and colours are written into each prompt; the pictures are not sent." }),
    },
    off: {
      title: t("board.style.use.off", { defaultValue: "Off" }),
      body: t("board.style.use.offBody", { defaultValue: "Keep the style here but leave the shots alone." }),
    },
  };
  return (
    <fieldset className="style-use">
      <legend>{t("board.style.useTitle", { defaultValue: "How shots use the style" })}</legend>
      <div className="style-use__radios">
        {STYLE_USES.map((value) => (
          <label key={value} className={`style-use__radio${current === value ? " is-active" : ""}`}>
            <input
              type="radio"
              name={`style-use-${project.id}`}
              value={value}
              checked={current === value}
              disabled={story.busy}
              onChange={() => void story.op("set_brand", { styleUse: value })}
            />
            <span>
              <strong>{labels[value].title}</strong>
              <span className="muted-text">{labels[value].body}</span>
            </span>
          </label>
        ))}
      </div>
    </fieldset>
  );
}
