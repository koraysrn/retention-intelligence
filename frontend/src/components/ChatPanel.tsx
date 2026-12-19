import type { FormEvent } from "react";
import type { ChatMessage, CustomerProfile } from "../types";
import { colors, font } from "../theme";
import { Dot, sendIcon, trashIcon } from "./ui";

const SUGGESTIONS = [
  "Which segments are most at risk?",
  "What are the top churn drivers?",
  "Which customers should we win back first?",
  "What offer maximizes retention ROI?",
];

interface ChatPanelProps {
  messages: ChatMessage[];
  typing: boolean;
  customer: CustomerProfile | null;
  chatInput: string;
  setChatInput: (value: string) => void;
  onSubmit: (e: FormEvent) => void;
  onSuggestion: (text: string) => void;
  onClear: () => void;
  onRemoveCustomer: () => void;
}

export function ChatPanel({
  messages,
  typing,
  customer,
  chatInput,
  setChatInput,
  onSubmit,
  onSuggestion,
  onClear,
  onRemoveCustomer,
}: ChatPanelProps) {
  return (
    <aside
      style={{
        width: "20%",
        minWidth: 300,
        maxWidth: 380,
        background: colors.sidebar,
        borderRight: `1px solid ${colors.border}`,
        display: "flex",
        flexDirection: "column",
        position: "sticky",
        top: 0,
        height: "100vh",
      }}
    >
      <div
        style={{
          padding: "16px 18px 14px",
          borderBottom: `1px solid ${colors.border}`,
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
        }}
      >
        <h2 style={{ margin: 0, fontSize: "1rem" }}>Assistant</h2>
        <button
          onClick={onClear}
          title="Clear conversation"
          style={{
            background: "#f1f5f9",
            border: 0,
            color: "#475569",
            width: 32,
            height: 32,
            borderRadius: 9,
            cursor: "pointer",
            display: "grid",
            placeItems: "center",
          }}
        >
          {trashIcon}
        </button>
      </div>

      {customer ? (
        <div
          style={{
            padding: "9px 16px",
            background: "#f8fafc",
            borderBottom: `1px solid ${colors.border}`,
            fontSize: "0.78rem",
            display: "flex",
            alignItems: "center",
            gap: 8,
            color: "#475569",
          }}
        >
          <span
            style={{
              background: colors.primarySoft,
              color: colors.primary,
              fontWeight: 600,
              padding: "3px 9px",
              borderRadius: 999,
              fontSize: "0.74rem",
            }}
          >
            {customer.name || customer.customer_id}
          </span>
          <span>context added</span>
          <button
            onClick={onRemoveCustomer}
            style={{
              border: 0,
              background: "transparent",
              color: "#94a3b8",
              cursor: "pointer",
              marginLeft: "auto",
              fontSize: "0.82rem",
            }}
          >
            remove
          </button>
        </div>
      ) : null}

      <div
        style={{
          flex: 1,
          overflowY: "auto",
          padding: 16,
          display: "flex",
          flexDirection: "column",
          gap: 10,
        }}
      >
        {messages.map((m, i) => (
          <div
            key={i}
            style={{
              alignSelf: m.role === "bot" ? "flex-start" : "flex-end",
              maxWidth: "88%",
              padding: "10px 13px",
              borderRadius: 14,
              background: m.role === "bot" ? "#f1f5f9" : colors.primary,
              color: m.role === "bot" ? "#1f2937" : "#ffffff",
              borderBottomLeftRadius: m.role === "bot" ? 6 : 14,
              borderBottomRightRadius: m.role === "bot" ? 14 : 6,
              fontSize: "0.86rem",
              lineHeight: 1.5,
              whiteSpace: "pre-wrap",
              wordBreak: "break-word",
            }}
          >
            {m.text}
          </div>
        ))}
        {typing ? (
          <div
            style={{
              alignSelf: "flex-start",
              display: "inline-flex",
              gap: 4,
              padding: "13px 15px",
              background: "#f1f5f9",
              borderRadius: 14,
              borderBottomLeftRadius: 6,
            }}
          >
            <Dot delay="0s" />
            <Dot delay="0.15s" />
            <Dot delay="0.3s" />
          </div>
        ) : null}
      </div>

      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          gap: 7,
          padding: "10px 14px 12px",
          borderTop: `1px solid ${colors.border}`,
          background: "#fbfcfe",
        }}
      >
        {SUGGESTIONS.map((s) => (
          <button
            key={s}
            onClick={() => onSuggestion(s)}
            style={{
              background: "#fff",
              border: `1px solid ${colors.border}`,
              color: "#475569",
              borderRadius: 999,
              padding: "6px 11px",
              fontSize: "0.74rem",
              cursor: "pointer",
              textAlign: "left",
              fontFamily: font,
            }}
          >
            {s}
          </button>
        ))}
      </div>

      <form
        onSubmit={onSubmit}
        style={{
          padding: "11px 14px 14px",
          borderTop: `1px solid ${colors.border}`,
          display: "flex",
          alignItems: "flex-end",
          gap: 8,
          background: "#fff",
        }}
      >
        <input
          value={chatInput}
          onChange={(e) => setChatInput(e.target.value)}
          placeholder="Ask about churn, segments, or campaigns..."
          style={{
            flex: 1,
            minWidth: 0,
            padding: "10px 13px",
            border: `1px solid ${colors.border}`,
            borderRadius: 12,
            fontSize: "0.88rem",
            fontFamily: font,
            color: colors.text,
            outline: "none",
          }}
        />
        <button
          type="submit"
          title="Send"
          style={{
            background: colors.primary,
            color: "#fff",
            border: 0,
            width: 40,
            height: 40,
            borderRadius: 11,
            cursor: "pointer",
            display: "grid",
            placeItems: "center",
            flexShrink: 0,
          }}
        >
          {sendIcon}
        </button>
      </form>
    </aside>
  );
}
