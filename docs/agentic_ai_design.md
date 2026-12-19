# Agentic AI / RAG Design

> **Status: prototype with production interfaces.** The shipped
> [`src/agents/rag.py`](../src/agents/rag.py) now has an embedding provider and
> vector store abstraction: a deterministic `HashingEmbedder` plus
> `InMemoryVectorStore` are used locally, and `PgVectorStore` is the pgvector
> adapter when `psycopg` and a database URL are configured. Citations,
> retrieval/prompt evaluation sets, structured output validation, role and
> approval tool policies and input/output/tool guardrails are implemented in
> the prototype path. Full production pgvector operations, reranking and
> platform SSO remain target work. See
> [`docs/architecture.md`](architecture.md) for status labels and
> [`docs/scripts_inventory.md`](scripts_inventory.md) for script ownership.

## Design target

Instead of sending standard emails to customers at high churn risk, a
multi-agent system would produce personalized content based on past purchases
and categories and, when necessary, forward a summary report to a sales
representative.

## 1. Workflow

```mermaid
flowchart LR
    T["Trigger: high risk + assignment to the experiment group"] --> O["Orchestrator Agent"]
    O --> P["Profile Agent: customer 360 (Feature Store + CDP)"]
    O --> R["RAG Agent: product catalog + campaign history + brand tone"]
    P --> G["Content Generation Agent (LLM): personalized offer draft"]
    R --> G
    G --> V["Validation Agent: tone, KVKK/GDPR, PII, hallucination"]
    V -->|"approve"| S["Dispatch Agent: ESP / CRM"]
    V -->|"reject / suspicious"| E["Escalation Agent"]
    E -->|"summary report + recommended action"| REP["Sales representative (CRM task)"]
```

## 2. Agents and Responsibilities

| Agent | Responsibility | Tools used |
|---|---|---|
| **Orchestrator** | Plans the workflow, invokes agents, manages retry/fallback | LangGraph state machine |
| **Profile Agent** | Customer history, category affinity, LTV, risk reason (SHAP) | Feature Store API, CRM |
| **RAG Agent** | Product catalog, past campaign performance, brand guideline context | pgvector, reranker |
| **Content Generation** | Produces personalized email/offer drafts | LLM (provider-agnostic) |
| **Validation (Guardrail)** | KVKK compliance, PII leak, incorrect discount/product claim checks | Rule set + LLM-as-judge |
| **Escalation** | Detects cases requiring human intervention, produces a summary report | CRM task API, summarization LLM |

## 3. RAG Design

```mermaid
flowchart TB
    DOC["Documents: product catalog, campaign history, brand guidelines"] --> CH["Chunking"]
    CH --> EMB["Embedding (OpenAI / bge / HashingEmbedder prototype)"]
    EMB --> VDB["pgvector (PgVectorStore adapter; InMemoryVectorStore prototype)"]
    Q["Customer context query"] --> RTR["Hybrid search + reranker (planned)"]
    VDB --> RTR
    RTR --> CTX["Grounding context with [doc-id] citations"]
    CTX --> LLM["LLM generation (with citations)"]
    LLM --> VER["verify_citations + structured output validation"]
```

- **Chunking:** Semantic chunking based on the structure of product and campaign
  documents.
- **Embeddings:** `HashingEmbedder` gives deterministic offline behavior;
  `OpenAIEmbedder` is wired for provider-backed embeddings.
- **Vector store:** `InMemoryVectorStore` for tests; `PgVectorStore` uses
  parameterized pgvector SQL when configured.
- **Citations:** retrieved chunks carry `id`, `source`, `score`; generated
  output must cite `[doc-id]` markers verified by `verify_citations`.
- **Evaluation:** `configs/eval/retrieval_eval.jsonl` and
  `configs/eval/prompt_eval.jsonl` run via `scripts/evaluate_rag.py` and
  `scripts/evaluate_prompts.py`.
- **Reranker:** target integration within the first k results (cohere/bge-reranker);
  not required for the local prototype.
- **Structured output:** `src/agents/structured_output.py` validates JSON
  responses with a strict Pydantic model and citation id allow-list.

## 4. Guardrail Layers

1. **Input layer:** `run_input_guardrails` checks non-empty/length limits and
   prompt-injection patterns on normalized text before the LLM sees it.
2. **Output layer:** `run_guardrails` checks PII, forbidden phrases, discount
   limits and prompt injection; citations are verified against retrieved chunk
   ids with `verify_citations`.
3. **Tool layer:** `run_tool_guardrails` and `src/agents/tool_policy.py` enforce
   role permissions (`admin` vs `read`), approval levels (`human_confirmation`
   for coupon sends), bounded Pydantic arguments and injection scanning.
4. **KVKK/GDPR:** PII is never sent to the LLM raw; it is masked first.
   Automated-decision notification and the right to erasure are supported.

## 5. Escalation Rules

Content is not sent automatically and the Escalation Agent takes over in the
following cases:

- The customer is in the **high LTV** segment and the content confidence score
  is low.
- Guardrail validation returned `red`.
- The customer history contains a **support complaint / sensitive situation**.
- The offer amount exceeds the approval threshold.

The Escalation Agent produces a summary for the sales representative containing:

```text
- Customer profile and risk reason (SHAP)
- Proposed offer and its rationale
- Signals requiring attention (complaint, cancellation tendency)
- Recommended action (call, special offer, win-back campaign)
```

## 6. Framework Selection

| Option | Advantages | Disadvantages |
|---|---|---|
| LangGraph | State machine, checkpoint, visualization, enterprise adoption | Learning curve |
| OpenAI Agents SDK | Simple, fast prototyping | Vendor dependency |
| CrewAI | High-level role-based | Finer control is harder |

**Recommendation:** LangGraph — for enterprise auditability (checkpoint,
tracing) and provider independence. LLM calls go through a **provider
abstraction layer** (OpenAI / Anthropic / Azure / Bedrock / Ollama).

## 7. Observability

- Every agent step is traced (LangSmith / Langfuse).
- Generated content, used context and validation results are logged for audit.
- On agent failures, retry + circuit breaker + a fallback template take over.
