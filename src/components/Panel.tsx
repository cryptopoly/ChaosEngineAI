import type { PropsWithChildren, ReactNode } from "react";

interface PanelProps extends PropsWithChildren {
  /** Left out on a page's first panel: the workspace header already carries the page's one title (D0176). */
  title?: string;
  subtitle?: string;
  actions?: ReactNode;
  className?: string;
}

export function Panel({ title, subtitle, actions, className, children }: PanelProps) {
  const hasHeader = Boolean(title || subtitle || actions);
  return (
    <section className={`panel ${className ?? ""}`.trim()}>
      {hasHeader ? (
        <div className="panel-header">
          <div>
            {title ? <h2>{title}</h2> : null}
            {subtitle ? <p>{subtitle}</p> : null}
          </div>
          {actions ? <div className="panel-actions">{actions}</div> : null}
        </div>
      ) : null}
      {children}
    </section>
  );
}
