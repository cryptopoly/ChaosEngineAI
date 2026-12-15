/** Draft or Full size: a two-way switch for one shot, or for every shot (neither on while the shots differ). */
import { useTranslation } from "react-i18next";
import type { SizeKind } from "../pictures/makingLogic";

export function SizeSwitch({ value, label, disabled, title, onChange }: {
  value: SizeKind | null;
  label: string;
  disabled?: boolean;
  title?: string;
  onChange: (size: SizeKind) => void;
}) {
  const { t } = useTranslation("studio");
  const names: Record<SizeKind, string> = {
    draft: t("flow.clips.size.draft", { defaultValue: "Draft" }),
    full: t("flow.clips.size.full", { defaultValue: "Full size" }),
  };
  return (
    <span className="flow-size" role="radiogroup" aria-label={label} title={title}>
      {(["draft", "full"] as const).map((size) => (
        <button key={size} type="button" role="radio" aria-checked={value === size} disabled={disabled}
          onClick={() => value !== size && onChange(size)}>
          {names[size]}
        </button>
      ))}
    </span>
  );
}
