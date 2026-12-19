import type { Insight } from "../types";
import { colors } from "../theme";
import { Card, SectionTitle } from "./ui";

export function InsightList({
  insights,
  dashboardError,
}: {
  insights: Insight[];
  dashboardError: string;
}) {
  return (
    <Card>
      <SectionTitle title="Business Insights" subtitle="Five data-backed takeaways." />
      <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
        {insights.length === 0 ? (
          <div style={{ color: colors.muted, fontSize: "0.86rem" }}>
            {dashboardError ? "Insights unavailable." : "Loading insights..."}
          </div>
        ) : (
          insights.map((ins, i) => (
            <div key={i} style={{ display: "flex", gap: 10, alignItems: "flex-start" }}>
              <span
                style={{
                  width: 22,
                  height: 22,
                  borderRadius: 999,
                  background: colors.primarySoft,
                  color: colors.primary,
                  display: "grid",
                  placeItems: "center",
                  fontSize: "0.72rem",
                  fontWeight: 700,
                  flexShrink: 0,
                }}
              >
                {i + 1}
              </span>
              <div>
                <div style={{ fontWeight: 700, fontSize: "0.86rem" }}>{ins.title}</div>
                <div style={{ color: colors.muted, fontSize: "0.82rem" }}>{ins.text}</div>
              </div>
            </div>
          ))
        )}
      </div>
    </Card>
  );
}
