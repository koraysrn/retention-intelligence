import type { FormEvent } from "react";
import {
  baseFont,
  colors,
  font,
  fmtBool,
  fmtCurrency,
  fmtDate,
  fmtNum,
  fmtPct,
  riskTierColor,
} from "./theme";
import {
  activityIcon,
  alertIcon,
  Card,
  CategoryCard,
  clockIcon,
  KpiCard,
  mouseIcon,
  percentIcon,
  SectionTitle,
  starIcon,
  trendIcon,
  usersIcon,
} from "./components/ui";
import { ChatPanel } from "./components/ChatPanel";
import { CustomerPanel } from "./components/CustomerPanel";
import { InsightList } from "./components/InsightList";
import { useChat } from "./hooks/useChat";
import { useCustomerProfile } from "./hooks/useCustomerProfile";
import { useDashboardData } from "./hooks/useDashboardData";

export default function App() {
  const dashboard = useDashboardData();
  const markAuthRequired = () => dashboard.setAuthRequired(true);
  const customerState = useCustomerProfile(markAuthRequired);
  const { customer } = customerState;
  const chat = useChat(customer?.customer_id ?? null, markAuthRequired);

  const riskDistribution = dashboard.summary?.risk_distribution ?? {};
  const riskTotal = Object.values(riskDistribution).reduce((a, b) => a + b, 0) || 1;

  return (
    <div style={{ ...baseFont, display: "flex", minHeight: "100vh" }}>
      <ChatPanel
        messages={chat.messages}
        typing={chat.typing}
        customer={customer}
        chatInput={chat.chatInput}
        setChatInput={chat.setChatInput}
        onSubmit={chat.submitChat}
        onSuggestion={chat.sendSuggestion}
        onClear={chat.clearChat}
        onRemoveCustomer={() => customerState.setCustomer(null)}
      />

      <main
        style={{
          flex: 1,
          minWidth: 0,
          background: colors.bg,
          overflowY: "auto",
        }}
      >
        <header
          style={{
            background: colors.card,
            borderBottom: `1px solid ${colors.border}`,
            padding: "16px 24px",
            position: "sticky",
            top: 0,
            zIndex: 2,
          }}
        >
          <h1
            style={{
              margin: 0,
              fontSize: "1.18rem",
              fontWeight: 700,
              letterSpacing: "-0.02em",
              maxWidth: 1280,
              marginInline: "auto",
            }}
          >
            Retention Intelligence
          </h1>
        </header>

        <div
          style={{
            maxWidth: 1280,
            margin: "0 auto",
            padding: "20px 24px 48px",
            display: "flex",
            flexDirection: "column",
            gap: 16,
          }}
        >
          {dashboard.dashboardLoading ? (
            <Card>
              <div style={{ color: colors.muted, fontSize: "0.88rem" }}>
                Loading dashboard data...
              </div>
            </Card>
          ) : null}

          {!dashboard.dashboardLoading && dashboard.dashboardError ? (
            <Card style={{ borderColor: colors.high, background: "#fef2f2" }}>
              <div style={{ color: colors.high, fontSize: "0.88rem", fontWeight: 600 }}>
                {dashboard.dashboardError}
              </div>
              {dashboard.authRequired ? (
                <form
                  onSubmit={dashboard.signIn}
                  style={{ display: "flex", gap: 8, marginTop: 10, flexWrap: "wrap" }}
                >
                  <input
                    type="password"
                    value={dashboard.apiKeyInput}
                    onChange={(e) => dashboard.setApiKeyInput(e.target.value)}
                    placeholder="API key"
                    aria-label="API key"
                    style={{
                      flex: 1,
                      minWidth: 200,
                      padding: "9px 12px",
                      border: `1px solid ${colors.border}`,
                      borderRadius: 10,
                      fontSize: "0.86rem",
                      fontFamily: font,
                      color: colors.text,
                      outline: "none",
                      background: "#fff",
                    }}
                  />
                  <button
                    type="submit"
                    disabled={dashboard.signingIn}
                    style={{
                      background: colors.primary,
                      color: "#fff",
                      border: 0,
                      borderRadius: 10,
                      padding: "0 16px",
                      fontWeight: 600,
                      fontSize: "0.86rem",
                      cursor: dashboard.signingIn ? "wait" : "pointer",
                      fontFamily: font,
                    }}
                  >
                    {dashboard.signingIn ? "Signing in..." : "Sign in"}
                  </button>
                </form>
              ) : (
                <button
                  onClick={() => void dashboard.loadDashboard()}
                  style={{
                    marginTop: 10,
                    background: colors.primary,
                    color: "#fff",
                    border: 0,
                    borderRadius: 10,
                    padding: "8px 16px",
                    fontWeight: 600,
                    fontSize: "0.84rem",
                    cursor: "pointer",
                    fontFamily: font,
                  }}
                >
                  Retry
                </button>
              )}
            </Card>
          ) : null}

          {!dashboard.dashboardLoading &&
          !dashboard.dashboardError &&
          dashboard.summary &&
          dashboard.summary.available === false ? (
            <Card>
              <div style={{ color: colors.muted, fontSize: "0.88rem" }}>
                No scored data is available yet. Run the batch scoring pipeline to populate
                the dashboard.
              </div>
            </Card>
          ) : null}

          {!dashboard.dashboardLoading &&
          !dashboard.dashboardError &&
          dashboard.summary?.available !== false ? (
            <>
              <section
                style={{
                  display: "grid",
                  gridTemplateColumns: "repeat(auto-fit, minmax(200px, 1fr))",
                  gap: 14,
                }}
              >
                <KpiCard
                  label="Total Customers"
                  value={
                    dashboard.summary ? fmtNum(dashboard.summary.total_customers) : "-"
                  }
                  accent={colors.primary}
                  icon={usersIcon}
                />
                <KpiCard
                  label="High Risk"
                  value={dashboard.summary ? fmtNum(dashboard.summary.high_risk_count) : "-"}
                  accent={colors.high}
                  icon={alertIcon}
                />
                <KpiCard
                  label="Avg Churn Probability"
                  value={
                    dashboard.summary
                      ? fmtPct((dashboard.summary.avg_churn_probability ?? 0) * 100)
                      : "-"
                  }
                  accent={colors.medium}
                  icon={percentIcon}
                />
              </section>

              <CustomerPanel
                customerInput={customerState.customerInput}
                setCustomerInput={customerState.setCustomerInput}
                onSubmit={customerState.analyzeCustomer}
                loadingCustomer={customerState.loadingCustomer}
                customerError={customerState.customerError}
                customer={customer}
                fmtPct={fmtPct}
              />

              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "repeat(auto-fit, minmax(320px, 1fr))",
                  gap: 16,
                }}
              >
                <CategoryCard
                  title="Sales Performance"
                  accent={colors.low}
                  icon={trendIcon}
                  boxes={[
                    {
                      label: "Total Orders",
                      value: customer
                        ? fmtNum(customer.total_orders)
                        : fmtNum(dashboard.population?.total_orders_avg),
                      hint: customer ? "Orders placed so far" : "Avg orders per customer",
                    },
                    {
                      label: "Total Spend (USD)",
                      value: customer
                        ? fmtCurrency(customer.total_spend_usd)
                        : fmtCurrency(dashboard.population?.total_spend_sum),
                      hint: customer ? "Lifetime spend" : "Total across all customers",
                    },
                    {
                      label: "Avg Basket Value",
                      value: customer
                        ? fmtCurrency(customer.avg_order_value)
                        : fmtCurrency(dashboard.population?.avg_order_value_avg),
                      hint: "Spend per order",
                    },
                    {
                      label: "Avg Discount Rate",
                      value: customer
                        ? fmtPct(customer.avg_discount_pct)
                        : fmtPct(dashboard.population?.avg_discount_pct_avg),
                      hint: "Discount usage habit",
                    },
                    {
                      label: "Predicted CLV (12m)",
                      value: customer
                        ? fmtCurrency(customer.predicted_clv)
                        : fmtCurrency(dashboard.population?.predicted_clv_avg),
                      hint: "BG/NBD + Gamma-Gamma",
                    },
                  ]}
                />
                <CategoryCard
                  title="Customer Profile"
                  accent={colors.primary}
                  icon={usersIcon}
                  boxes={[
                    {
                      label: "Demographics",
                      value: customer
                        ? [
                            customer.age ? `${customer.age} yrs` : "",
                            customer.age_group,
                            customer.country,
                          ]
                            .filter(Boolean)
                            .join(" · ")
                        : `${fmtNum(dashboard.population?.age_avg)} yrs avg · ${fmtNum(
                            dashboard.population?.total_customers,
                          )} customers`,
                      hint: customer ? "Age, group, country" : "Population average",
                    },
                    {
                      label: "Segment",
                      value: customer ? customer.segment : dashboard.population?.segment_top ?? "-",
                      hint: "RFM + K-Means cluster",
                    },
                    {
                      label: "CLV Tier",
                      value: customer
                        ? customer.predicted_clv_tier
                        : dashboard.population?.clv_tier_top ?? "-",
                      hint: "Predicted lifetime value",
                    },
                    {
                      label: "Repeat Customer",
                      value: customer
                        ? fmtBool(customer.is_repeat_customer)
                        : fmtPct(dashboard.population?.repeat_rate),
                      hint: customer ? "Purchased more than once" : "Repeat purchase rate",
                    },
                  ]}
                />
                <CategoryCard
                  title="Digital Engagement"
                  accent={colors.medium}
                  icon={activityIcon}
                  boxes={[
                    {
                      label: "Total Sessions",
                      value: customer
                        ? fmtNum(customer.total_sessions)
                        : fmtNum(dashboard.population?.total_sessions_avg),
                      hint: "Site / app opens",
                    },
                    {
                      label: "Preferred Device (Session)",
                      value:
                        customer?.preferred_device_sess ??
                        dashboard.population?.device_sess_top ??
                        "-",
                      hint: "Most used device",
                    },
                    {
                      label: "Preferred Source (Session)",
                      value:
                        customer?.preferred_source_sess ??
                        dashboard.population?.source_sess_top ??
                        "-",
                      hint: "Traffic source",
                    },
                    {
                      label: "Cart Abandonment",
                      value: customer
                        ? fmtBool(customer.has_abandoned_cart)
                        : fmtPct(dashboard.population?.cart_abandon_rate),
                      hint: customer ? "Left a cart behind" : "Cart abandonment rate",
                    },
                    {
                      label: "Cart Abandon Risk",
                      value: customer
                        ? fmtPct((customer.cart_abandon_probability ?? 0) * 100, 0)
                        : fmtPct(dashboard.population?.cart_abandon_prob_avg),
                      hint: "Model propensity",
                    },
                  ]}
                />
                <CategoryCard
                  title="Experience & Preferences"
                  accent="#0f766e"
                  icon={starIcon}
                  boxes={[
                    {
                      label: "Preferred Payment",
                      value:
                        customer?.preferred_payment ?? dashboard.population?.payment_top ?? "-",
                      hint: "Card, PayPal, COD...",
                    },
                    {
                      label: "Preferred Device (Order)",
                      value:
                        customer?.preferred_device_ord ??
                        dashboard.population?.device_ord_top ??
                        "-",
                      hint: "Device used to order",
                    },
                    {
                      label: "Preferred Source (Order)",
                      value:
                        customer?.preferred_source ?? dashboard.population?.source_ord_top ?? "-",
                      hint: "Order channel",
                    },
                    {
                      label: "Top Category",
                      value:
                        customer?.top_category_bought ??
                        dashboard.population?.top_category ??
                        "-",
                      hint: "Most bought category",
                    },
                    {
                      label: "Avg Rating",
                      value:
                        customer?.avg_rating_given != null
                          ? String(customer.avg_rating_given)
                          : dashboard.population?.avg_rating_avg != null
                            ? String(dashboard.population.avg_rating_avg)
                            : "-",
                      hint: "Average review score",
                    },
                    {
                      label: "Discount Sensitivity",
                      value: customer
                        ? fmtPct(customer.discount_sensitivity, 0)
                        : fmtPct(dashboard.population?.discount_sensitivity_avg),
                      hint: "Incentive propensity",
                    },
                  ]}
                />
                <CategoryCard
                  title="Behavior Boxes"
                  accent="#db2777"
                  icon={mouseIcon}
                  boxes={[
                    {
                      label: "Last Session Date",
                      value: customer ? fmtDate(customer.last_session_date) : "-",
                      hint: customer ? "Most recent visit" : "Select a customer to view",
                    },
                    {
                      label: "Preferred Source",
                      value: customer ? customer.preferred_source ?? "-" : "-",
                      hint: customer ? "Most frequent order channel" : "Select a customer to view",
                    },
                    {
                      label: "Last Order Date",
                      value: customer ? fmtDate(customer.last_order_date) : "-",
                      hint: customer ? "Most recent purchase" : "Select a customer to view",
                    },
                  ]}
                />
                <CategoryCard
                  title="Time Boxes"
                  accent="#7c3aed"
                  icon={clockIcon}
                  boxes={[
                    {
                      label: "Signup Date",
                      value: customer ? fmtDate(customer.signup_date) : "-",
                      hint: customer ? "First registered date" : "Select a customer to view",
                    },
                    {
                      label: "First Session Date",
                      value: customer ? fmtDate(customer.first_session_date) : "-",
                      hint: customer ? "First site / app visit" : "Select a customer to view",
                    },
                  ]}
                />
              </div>

              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "repeat(auto-fit, minmax(320px, 1fr))",
                  gap: 16,
                }}
              >
                <Card>
                  <SectionTitle title="Risk Distribution" />
                  <div style={{ display: "flex", flexDirection: "column", gap: 13 }}>
                    {Object.entries(riskDistribution).map(([tier, count]) => {
                      const pct = (count / riskTotal) * 100;
                      return (
                        <div
                          key={tier}
                          style={{
                            display: "grid",
                            gridTemplateColumns: "78px 1fr 56px",
                            alignItems: "center",
                            gap: 12,
                          }}
                        >
                          <span
                            style={{
                              fontSize: "0.82rem",
                              color: colors.muted,
                              textTransform: "capitalize",
                            }}
                          >
                            {tier}
                          </span>
                          <div
                            style={{
                              background: "#eef1f5",
                              borderRadius: 999,
                              height: 10,
                              overflow: "hidden",
                            }}
                          >
                            <div
                              style={{
                                width: `${pct.toFixed(1)}%`,
                                height: "100%",
                                borderRadius: 999,
                                background: riskTierColor(tier),
                              }}
                            />
                          </div>
                          <span
                            style={{
                              textAlign: "right",
                              fontSize: "0.82rem",
                              fontWeight: 600,
                              fontVariantNumeric: "tabular-nums",
                            }}
                          >
                            {fmtNum(count)}
                          </span>
                        </div>
                      );
                    })}
                    {Object.keys(riskDistribution).length === 0 ? (
                      <div style={{ color: colors.muted, fontSize: "0.86rem" }}>
                        No risk data available.
                      </div>
                    ) : null}
                  </div>
                </Card>

                <InsightList
                  insights={dashboard.insights}
                  dashboardError={dashboard.dashboardError}
                />
              </div>
            </>
          ) : null}
        </div>
      </main>
    </div>
  );
}
