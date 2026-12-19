import type { CSSProperties } from "react";

export const colors = {
  bg: "#f6f7f9",
  card: "#ffffff",
  text: "#111827",
  muted: "#6b7280",
  border: "#e5e7eb",
  primary: "#2563eb",
  primarySoft: "#eff6ff",
  high: "#dc2626",
  medium: "#d97706",
  low: "#16a34a",
  sidebar: "#ffffff",
};

export const font =
  '"Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif';

export const baseFont: CSSProperties = {
  fontFamily: font,
  color: colors.text,
};

export const cardStyle: CSSProperties = {
  background: colors.card,
  border: `1px solid ${colors.border}`,
  borderRadius: 14,
  padding: 18,
  boxShadow: "0 1px 2px rgba(17,24,39,0.04), 0 4px 16px rgba(17,24,39,0.04)",
};

export const sectionTitleStyle: CSSProperties = {
  margin: 0,
  fontSize: "1.02rem",
  fontWeight: 700,
  letterSpacing: "-0.01em",
};

export const sectionSubStyle: CSSProperties = {
  margin: "3px 0 0",
  color: colors.muted,
  fontSize: "0.82rem",
};

export function fmtNum(value: number | null | undefined): string {
  if (value == null) return "-";
  return Number(value).toLocaleString("en-US", { maximumFractionDigits: 2 });
}

export function fmtCurrency(value: number | null | undefined): string {
  if (value == null) return "-";
  return (
    "$" +
    Number(value).toLocaleString("en-US", {
      maximumFractionDigits: value >= 1000 ? 0 : 2,
    })
  );
}

export function fmtPct(value: number | null | undefined, digits = 1): string {
  if (value == null) return "-";
  return (
    Number(value).toLocaleString("en-US", {
      maximumFractionDigits: digits,
    }) + "%"
  );
}

export function fmtDate(value: string | null | undefined): string {
  if (!value) return "-";
  const d = new Date(value);
  if (Number.isNaN(d.getTime())) return value;
  return d.toLocaleDateString("en-US", {
    year: "numeric",
    month: "short",
    day: "numeric",
  });
}

export function fmtBool(value: number | null | undefined): string {
  if (value == null) return "-";
  return value === 1 ? "Yes" : "No";
}

export const riskTierColor = (tier: string): string =>
  tier === "high" ? colors.high : tier === "medium" ? colors.medium : colors.low;
