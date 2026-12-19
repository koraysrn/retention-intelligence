import type { CSSProperties, ReactNode } from "react";
import { cardStyle, colors, sectionSubStyle, sectionTitleStyle } from "../theme";

export function Card({ children, style }: { children: ReactNode; style?: CSSProperties }) {
  return <div style={{ ...cardStyle, ...style }}>{children}</div>;
}

export function SectionTitle({ title, subtitle }: { title: string; subtitle?: string }) {
  return (
    <div style={{ marginBottom: 14 }}>
      <h2 style={sectionTitleStyle}>{title}</h2>
      {subtitle ? <p style={sectionSubStyle}>{subtitle}</p> : null}
    </div>
  );
}

export function KpiCard({
  label,
  value,
  accent,
  icon,
}: {
  label: string;
  value: string;
  accent: string;
  icon: ReactNode;
}) {
  return (
    <Card style={{ display: "flex", alignItems: "center", gap: 13, padding: 16 }}>
      <div
        style={{
          width: 46,
          height: 46,
          borderRadius: 13,
          display: "grid",
          placeItems: "center",
          color: accent,
          background: `${accent}14`,
          border: `1px solid ${accent}2e`,
          flexShrink: 0,
        }}
      >
        {icon}
      </div>
      <div>
        <div style={{ color: colors.muted, fontSize: "0.78rem" }}>{label}</div>
        <div
          style={{
            fontSize: "1.5rem",
            fontWeight: 750,
            letterSpacing: "-0.02em",
            fontVariantNumeric: "tabular-nums",
            marginTop: 2,
          }}
        >
          {value}
        </div>
      </div>
    </Card>
  );
}

export function MetricBox({
  label,
  value,
  hint,
}: {
  label: string;
  value: string;
  hint?: string;
}) {
  return (
    <div
      style={{
        background: "#f8fafc",
        border: `1px solid ${colors.border}`,
        borderRadius: 11,
        padding: "11px 13px",
      }}
    >
      <div style={{ color: colors.muted, fontSize: "0.7rem" }}>{label}</div>
      <div
        style={{
          fontSize: "1rem",
          fontWeight: 700,
          fontVariantNumeric: "tabular-nums",
          marginTop: 3,
          wordBreak: "break-word",
        }}
      >
        {value}
      </div>
      {hint ? (
        <div style={{ color: colors.muted, fontSize: "0.68rem", marginTop: 3 }}>{hint}</div>
      ) : null}
    </div>
  );
}

export function CategoryCard({
  title,
  icon,
  accent,
  boxes,
}: {
  title: string;
  icon: ReactNode;
  accent: string;
  boxes: { label: string; value: string; hint?: string }[];
}) {
  return (
    <Card>
      <div style={{ display: "flex", alignItems: "center", gap: 9, marginBottom: 12 }}>
        <div
          style={{
            width: 30,
            height: 30,
            borderRadius: 9,
            display: "grid",
            placeItems: "center",
            color: accent,
            background: `${accent}1f`,
            border: `1px solid ${accent}2e`,
          }}
        >
          {icon}
        </div>
        <span style={{ fontWeight: 700, fontSize: "0.92rem" }}>{title}</span>
      </div>
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fill, minmax(180px, 1fr))",
          gap: 10,
        }}
      >
        {boxes.map((b) => (
          <MetricBox key={b.label} label={b.label} value={b.value} hint={b.hint} />
        ))}
      </div>
    </Card>
  );
}

export function Dot({ delay }: { delay: string }) {
  return (
    <span
      style={{
        width: 6,
        height: 6,
        borderRadius: "50%",
        background: "#94a3b8",
        animation: "bounce 1.2s infinite ease-in-out",
        animationDelay: delay,
      }}
    />
  );
}

const iconProps = {
  width: 18,
  height: 18,
  viewBox: "0 0 24 24",
  fill: "none",
  stroke: "currentColor",
  strokeWidth: 2,
  strokeLinecap: "round" as const,
  strokeLinejoin: "round" as const,
};

export const usersIcon = (
  <svg {...iconProps}>
    <path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2" />
    <circle cx="9" cy="7" r="4" />
    <path d="M22 21v-2a4 4 0 0 0-3-3.87" />
    <path d="M16 3.13a4 4 0 0 1 0 7.75" />
  </svg>
);
export const alertIcon = (
  <svg {...iconProps}>
    <path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z" />
    <path d="M12 9v4" />
    <path d="M12 17h.01" />
  </svg>
);
export const percentIcon = (
  <svg {...iconProps}>
    <line x1="19" x2="5" y1="5" y2="19" />
    <circle cx="6.5" cy="6.5" r="2.5" />
    <circle cx="17.5" cy="17.5" r="2.5" />
  </svg>
);
export const trendIcon = (
  <svg {...iconProps}>
    <path d="m22 7-8.5 8.5-5-5L2 17" />
    <path d="M16 7h6v6" />
  </svg>
);
export const activityIcon = (
  <svg {...iconProps}>
    <path d="M22 12h-4l-3 9L9 3l-3 9H2" />
  </svg>
);
export const clockIcon = (
  <svg {...iconProps}>
    <circle cx="12" cy="12" r="10" />
    <polyline points="12 6 12 12 16 14" />
  </svg>
);
export const mouseIcon = (
  <svg {...iconProps}>
    <rect x="6" y="2.5" width="12" height="19" rx="6" />
    <path d="M12 7v4" />
  </svg>
);
export const starIcon = (
  <svg {...iconProps}>
    <polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2" />
  </svg>
);
export const sendIcon = (
  <svg {...iconProps}>
    <path d="M22 2 11 13" />
    <path d="M22 2l-7 20-4-9-9-4 20-7z" />
  </svg>
);
export const trashIcon = (
  <svg {...iconProps}>
    <path d="M3 6h18" />
    <path d="M8 6V4a1 1 0 0 1 1-1h6a1 1 0 0 1 1 1v2" />
    <path d="m19 6-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6" />
  </svg>
);
