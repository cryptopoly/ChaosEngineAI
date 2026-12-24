/** The count beside a text field's label. The field takes a longer text than fits, so nothing pasted is lost without a
 * word: over the limit the count says by how much (SND-16). */
import { useTranslation } from "react-i18next";

export function CharacterCount({ count, max }: { count: number; max: number }) {
  const { t } = useTranslation("studio");
  const over = count - max;
  return (
    <small className={over > 0 ? "music-studio__over" : "muted-text"}>
      {count} / {max}
      {over > 0 ? ` · ${t("musicPages.tooMany", { defaultValue: "{n, plural, one {# character too many} other {# characters too many}}", n: over })}` : null}
    </small>
  );
}
