/**
 * The Shots step's own monochrome icons (stroke `currentColor`, no fill), drawn on the 16 unit grid of the step flow's
 * design: the writer's pen, Extend (an arrow to a cut line) and a warning mark.
 */
import type { SVGProps } from "react";

type IconProps = Omit<SVGProps<SVGSVGElement>, "children">;

const base: SVGProps<SVGSVGElement> = {
  xmlns: "http://www.w3.org/2000/svg",
  width: 14,
  height: 14,
  viewBox: "0 0 16 16",
  fill: "none",
  stroke: "currentColor",
  strokeWidth: 1.5,
  strokeLinecap: "round",
  strokeLinejoin: "round",
  "aria-hidden": true,
};

export function PenIcon(props: IconProps) {
  return (
    <svg {...base} {...props}>
      <path d="M11 2.8l2.2 2.2-7.6 7.6-3 .8.8-3z" />
    </svg>
  );
}

export function ExtendIcon(props: IconProps) {
  return (
    <svg {...base} {...props}>
      <path d="M2 8h8.5M7.5 5l3 3-3 3M13.5 3v10" />
    </svg>
  );
}

export function WarnIcon(props: IconProps) {
  return (
    <svg {...base} {...props}>
      <path d="M8 2.2l6.3 11.3H1.7z" />
      <path d="M8 6.6v3.2M8 11.6v.3" />
    </svg>
  );
}
