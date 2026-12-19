import type { FormEvent } from "react";
import type { CustomerProfile } from "../types";
import { colors, font, riskTierColor } from "../theme";
import { Card, SectionTitle } from "./ui";

interface CustomerPanelProps {
  customerInput: string;
  setCustomerInput: (value: string) => void;
  onSubmit: (e: FormEvent) => void;
  loadingCustomer: boolean;
  customerError: string;
  customer: CustomerProfile | null;
  fmtPct: (value: number | null | undefined, digits?: number) => string;
}

export function CustomerPanel({
  customerInput,
  setCustomerInput,
  onSubmit,
  loadingCustomer,
  customerError,
  customer,
  fmtPct,
}: CustomerPanelProps) {
  return (
    <Card style={{ padding: 14 }}>
      <SectionTitle title="Customer Analysis" />
      <form onSubmit={onSubmit} style={{ display: "flex", gap: 8, marginBottom: 10 }}>
        <input
          value={customerInput}
          onChange={(e) => setCustomerInput(e.target.value)}
          placeholder="Enter customer ID (e.g. 1)"
          style={{
            flex: 1,
            minWidth: 0,
            padding: "10px 13px",
            border: `1px solid ${colors.border}`,
            borderRadius: 10,
            fontSize: "0.9rem",
            fontFamily: font,
            color: colors.text,
            outline: "none",
            background: "#f8fafc",
          }}
        />
        <button
          type="submit"
          style={{
            background: colors.primary,
            color: "#fff",
            border: 0,
            borderRadius: 10,
            padding: "0 18px",
            fontWeight: 600,
            fontSize: "0.88rem",
            cursor: "pointer",
            fontFamily: font,
          }}
        >
          Analyze
        </button>
      </form>

      {loadingCustomer ? (
        <div style={{ color: colors.muted, fontSize: "0.86rem" }}>Analyzing customer...</div>
      ) : customerError ? (
        <div style={{ color: colors.high, fontSize: "0.86rem" }}>{customerError}</div>
      ) : customer ? (
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: 14,
            flexWrap: "wrap",
            padding: "10px 12px",
            border: `1px dashed ${colors.border}`,
            borderRadius: 10,
            background: "#fbfcfe",
          }}
        >
          <span style={{ fontWeight: 700 }}>{customer.name}</span>
          <span style={{ color: colors.muted, fontSize: "0.82rem" }}>#{customer.customer_id}</span>
          <span
            style={{
              fontSize: "0.74rem",
              fontWeight: 700,
              padding: "4px 11px",
              borderRadius: 999,
              textTransform: "capitalize",
              background: `${riskTierColor(customer.risk_tier)}1f`,
              color: riskTierColor(customer.risk_tier),
            }}
          >
            {customer.risk_tier} risk
          </span>
          <span style={{ fontWeight: 750, fontVariantNumeric: "tabular-nums" }}>
            {fmtPct(customer.churn_probability * 100, 0)}
          </span>
        </div>
      ) : (
        <div
          style={{
            color: colors.muted,
            fontSize: "0.84rem",
            padding: "10px 12px",
            border: `1px dashed ${colors.border}`,
            borderRadius: 10,
            background: "#fbfcfe",
          }}
        >
          Enter a customer ID above to see risk score and profile.
        </div>
      )}
    </Card>
  );
}
