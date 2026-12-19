import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import App from "../App";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function jsonResponse(body: unknown, status = 200): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => body,
  } as Response;
}

const SUMMARY = {
  available: true,
  total_customers: 1200,
  avg_churn_probability: 0.42,
  high_risk_count: 120,
  risk_distribution: { low: 900, medium: 180, high: 120 },
};

const CUSTOMER = {
  customer_id: "42",
  name: "Alice Demo",
  email: "[EMAIL]",
  country: "UK",
  age: 35,
  age_group: "35-44",
  clv_tier: "high",
  signup_date: "2021-01-01",
  first_session_date: "2021-01-02",
  total_orders: 4,
  total_spend_usd: 900,
  avg_order_value: 225,
  avg_discount_pct: 10,
  total_sessions: 12,
  has_abandoned_cart: 1,
  marketing_opt_in: true,
  is_repeat_customer: 1,
  top_category_bought: "Sports",
  preferred_device_ord: "mobile",
  preferred_source: "email",
  preferred_payment: "card",
  preferred_device_sess: "mobile",
  preferred_source_sess: "organic",
  avg_rating_given: 4.5,
  last_order_date: "2025-01-01",
  last_session_date: "2025-02-01",
  churn_probability: 0.81,
  risk_tier: "high",
  risk_explanation: "recency high",
  segment: "loyal",
  predicted_clv: 1500,
  predicted_clv_tier: "high",
  predicted_orders_12m: 3.2,
  cart_abandon_probability: 0.4,
  discount_sensitivity: 20,
};

function installApi(options: { requireSession?: boolean } = {}) {
  let authenticated = !options.requireSession;
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url === "/api/session") {
      const headers = (init?.headers ?? {}) as Record<string, string>;
      if (headers["X-API-Key"] !== "valid-key") {
        return jsonResponse({ detail: "Invalid API key" }, 401);
      }
      authenticated = true;
      return jsonResponse({ role: "admin" });
    }
    if (!authenticated) {
      return jsonResponse({ detail: "Not authenticated" }, 401);
    }
    if (url === "/api/summary") return jsonResponse(SUMMARY);
    if (url === "/api/insights") {
      return jsonResponse({ available: true, insights: [{ title: "Insight", text: "Body" }] });
    }
    if (url === "/api/population") {
      return jsonResponse({
        available: true,
        total_customers: 1200,
        age_avg: 35,
        total_orders_avg: 3,
        total_spend_sum: 10000,
        avg_order_value_avg: 200,
        avg_discount_pct_avg: 10,
        predicted_clv_avg: 900,
        segment_top: "loyal",
        clv_tier_top: "high",
        repeat_rate: 60,
        total_sessions_avg: 10,
        device_sess_top: "mobile",
        source_sess_top: "email",
        cart_abandon_rate: 30,
        cart_abandon_prob_avg: 20,
        payment_top: "card",
        device_ord_top: "mobile",
        source_ord_top: "email",
        top_category: "Sports",
        avg_rating_avg: 4.3,
        discount_sensitivity_avg: 15,
      });
    }
    if (url === "/api/customers/42") return jsonResponse(CUSTOMER);
    if (url === "/api/chat") return jsonResponse({ reply: "Chat reply from API" });
    return jsonResponse({ detail: "Not found" }, 404);
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

describe("App flow", () => {
  it("renders dashboard, analyzes a customer and sends chat", async () => {
    const fetchMock = installApi();
    render(<App />);
    expect(await screen.findByText("Total Customers")).toBeTruthy();
    expect(await screen.findByText("1,200")).toBeTruthy();

    fireEvent.change(screen.getByPlaceholderText("Enter customer ID (e.g. 1)"), {
      target: { value: "42" },
    });
    fireEvent.click(screen.getByText("Analyze"));
    expect((await screen.findAllByText("Alice Demo")).length).toBeGreaterThan(0);

    fireEvent.change(
      screen.getByPlaceholderText("Ask about churn, segments, or campaigns..."),
      { target: { value: "Why is risk high?" } },
    );
    fireEvent.click(screen.getByTitle("Send"));
    expect(await screen.findByText("Chat reply from API")).toBeTruthy();
    const chatCalls = fetchMock.mock.calls.filter(([url]) => String(url) === "/api/chat");
    expect(chatCalls).toHaveLength(1);
    const chatInit = chatCalls[0][1] as RequestInit;
    expect(JSON.parse(String(chatInit.body))).toMatchObject({
      message: "Why is risk high?",
      customer_id: "42",
    });
  });

  it("shows an auth error screen on 401 and recovers after sign-in", async () => {
    const fetchMock = installApi({ requireSession: true });
    render(<App />);
    expect(await screen.findByText(/Authentication failed/)).toBeTruthy();
    expect(screen.getByPlaceholderText("API key")).toBeTruthy();
    expect(screen.getByText("Sign in")).toBeTruthy();

    fireEvent.change(screen.getByPlaceholderText("API key"), { target: { value: "bad-key" } });
    fireEvent.click(screen.getByText("Sign in"));
    await waitFor(() => {
      expect(screen.getByText(/Authentication failed/)).toBeTruthy();
    });

    fireEvent.change(screen.getByPlaceholderText("API key"), {
      target: { value: "valid-key" },
    });
    fireEvent.click(screen.getByText("Sign in"));
    expect(await screen.findByText("Total Customers")).toBeTruthy();
    const sessionCalls = fetchMock.mock.calls.filter(([url]) => String(url) === "/api/session");
    expect(sessionCalls.length).toBeGreaterThanOrEqual(2);
  });
});
