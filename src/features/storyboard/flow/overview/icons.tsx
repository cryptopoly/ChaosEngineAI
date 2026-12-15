/** The step flow's small monochrome icons (16 × 16, drawn with the text colour), shared by Overview and Export. */
const PATHS = {
  pen: <path d="M11 2.8l2.2 2.2-7.6 7.6-3 .8.8-3z" />,
  image: <><rect x="2" y="3" width="12" height="10" rx="1.5" /><circle cx="6" cy="6.5" r="1.2" /><path d="M2.5 12l4-4 3 3 2-2 2.5 2.5" /></>,
  video: <><rect x="1.5" y="4" width="9" height="8" rx="1.5" /><path d="M10.5 7l4-2v6l-4-2" /></>,
  music: <><path d="M6 12V4l7-1.5v8" /><circle cx="4.5" cy="12" r="1.5" /><circle cx="11.5" cy="10.5" r="1.5" /></>,
  wave: <path d="M2 8h1M4.5 5.5v5M7 3v10M9.5 5v6M12 6.5v3" />,
  info: <><circle cx="8" cy="8" r="6.2" /><path d="M8 7.2v4M8 4.8v.4" /></>,
  warn: <><path d="M8 2.2l6.3 11.3H1.7z" /><path d="M8 6.6v3.2M8 11.6v.3" /></>,
  stop: <><circle cx="8" cy="8" r="6.2" /><path d="M5.6 5.6l4.8 4.8M10.4 5.6l-4.8 4.8" /></>,
  ok: <><circle cx="8" cy="8" r="6.2" /><path d="M5.2 8.2l2 2 3.6-4" /></>,
  export: <path d="M8 2.5v7.5M5 5.5l3-3 3 3M3 10v3h10v-3" />,
};

export type IconName = keyof typeof PATHS;

export function Icon({ name, size = 16, className }: { name: IconName; size?: number; className?: string }) {
  return (
    <svg className={`flow-icon${className ? ` ${className}` : ""}`} viewBox="0 0 16 16" width={size} height={size} fill="none"
      stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {PATHS[name]}
    </svg>
  );
}
