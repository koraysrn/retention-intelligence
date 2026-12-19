# Privacy Policy: LLM Data Flow (KVKK / GDPR)

This document defines how customer data flows to LLM providers. The default
configuration is **data-minimizing**: raw PII is never sent, and financial or
order-level data is excluded unless an explicit policy flag is enabled.

## 1. Data Minimization

`customer_context()` sends only the minimum fields needed to answer a retention
question:

- risk tier and churn probability
- CLV tier and segment
- short risk explanation (model drivers, no feature values)

Customer name, email, phone, address, customer ID, exact age, session counts
and raw order history are **not** sent to the LLM.

## 2. Financial and Order Data Policy

Total spend, order count, average order value and discount history are treated
as confidential financial data. They are sent to a third-party LLM only when:

1. `LLM_ALLOW_FINANCIAL_CONTEXT=true` is set in the environment for the
   deployment, and
2. the provider is covered by a signed data-processing agreement (DPA), and
3. the change has passed privacy review.

The default is `false`. When disabled, `minimize_profile_for_llm()` drops those
fields from email-generation prompts as well.

## 3. PII Masking

All prompts, logs, audit records and LLM outputs pass through
`src/agents/pii.py`:

- emails -> `[EMAIL]`
- phone numbers (local and international) -> `[PHONE]`
- payment cards -> `[CARD]`
- national IDs -> `[NATIONAL_ID]`
- IBANs -> `[IBAN]`
- IPv4 addresses -> `[IPV4]`

Structured logging (`JsonFormatter`) and the action audit log
(`action_audit.jsonl`) sanitize messages and extra fields before writing. The
tests assert that neither logs nor audit files can contain raw PII.

## 4. Vendor and Retention Controls

- Only allow-listed providers (OpenAI, Anthropic, DeepSeek, Ollama) are
  configured; provider calls time out, retry with a bounded backoff and open a
  circuit breaker after repeated failures.
- Mock fallback can be disabled (`LLM_ALLOW_MOCK_FALLBACK=false`) so a provider
  outage fails loudly instead of silently generating template content.
- Audit records store customer IDs (pseudonymous identifiers) and action
  metadata, not message bodies or contact details.
- Data subject requests (access, erasure) are served from the customer profile
  store; logs and audit records contain no raw PII to erase.
