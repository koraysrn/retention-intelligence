import type {
  ChatResponse,
  CustomerProfile,
  InsightsResponse,
  Population,
  Summary,
} from "./types";

export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

function messageForStatus(status: number, detail: string): string {
  if (status === 401) {
    return detail
      ? `Authentication failed: ${detail}`
      : "Authentication required. Sign in with a valid API key.";
  }
  if (status === 403) return "Admin access is required for this action.";
  if (status === 404) return detail || "The requested resource was not found.";
  if (status === 413) return "The request is too large.";
  if (status === 429) return "Too many requests. Please wait and try again.";
  if (status >= 500) return "The API server encountered an error. Please try again.";
  return detail || `Request failed with status ${status}.`;
}

const DEFAULT_TIMEOUT_MS = 15000;
const MAX_GET_RETRIES = 2;
const RETRY_BASE_DELAY_MS = 250;

interface RequestOptions {
  timeoutMs?: number;
  retries?: number;
}

function buildHeaders(
  extra: Record<string, string> = {},
  jsonBody = false,
): Record<string, string> {
  const headers: Record<string, string> = { Accept: "application/json", ...extra };
  if (jsonBody) headers["Content-Type"] = "application/json";
  return headers;
}

function isRetryableStatus(status: number): boolean {
  return status === 429 || status >= 500;
}

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function fetchWithTimeout(
  url: string,
  init: RequestInit,
  timeoutMs: number,
): Promise<Response> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, {
      ...init,
      credentials: "same-origin",
      signal: controller.signal,
    });
  } finally {
    clearTimeout(timer);
  }
}

async function request<T>(
  url: string,
  init: RequestInit = {},
  options: RequestOptions = {},
): Promise<T> {
  const method = (init.method ?? "GET").toUpperCase();
  const retries = options.retries ?? (method === "GET" ? MAX_GET_RETRIES : 0);
  const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  let attempt = 0;

  while (true) {
    try {
      const resp = await fetchWithTimeout(url, init, timeoutMs);
      if (!resp.ok) {
        let detail = "";
        try {
          const body = (await resp.json()) as { detail?: unknown };
          if (typeof body.detail === "string") detail = body.detail;
        } catch {
          // Non-JSON error response; keep the status-only message.
        }
        const error = new ApiError(messageForStatus(resp.status, detail), resp.status);
        if (attempt < retries && isRetryableStatus(resp.status)) {
          attempt += 1;
          await delay(RETRY_BASE_DELAY_MS * attempt);
          continue;
        }
        throw error;
      }
      return (await resp.json()) as T;
    } catch (err) {
      if (err instanceof ApiError) throw err;
      if (attempt < retries) {
        attempt += 1;
        await delay(RETRY_BASE_DELAY_MS * attempt);
        continue;
      }
      const timedOut = err instanceof DOMException && err.name === "AbortError";
      throw new ApiError(
        timedOut
          ? "The API request timed out. Please try again."
          : "Network error: the API server could not be reached.",
        0,
      );
    }
  }
}

async function getJSON<T>(url: string): Promise<T> {
  return request<T>(url, { headers: buildHeaders() });
}

async function postJSON<T>(
  url: string,
  body: unknown,
  extraHeaders: Record<string, string> = {},
): Promise<T> {
  return request<T>(url, {
    method: "POST",
    headers: buildHeaders(extraHeaders, true),
    body: JSON.stringify(body),
  });
}

export function errorMessage(error: unknown, fallback: string): string {
  return error instanceof Error && error.message ? error.message : fallback;
}

export function isUnauthorized(error: unknown): boolean {
  return error instanceof ApiError && error.status === 401;
}

export const getSummary = () => getJSON<Summary>("/api/summary");

export const getCustomer = (customerId: string) =>
  getJSON<CustomerProfile>(`/api/customers/${encodeURIComponent(customerId)}`);

export const getInsights = () => getJSON<InsightsResponse>("/api/insights");

export const getPopulation = () => getJSON<Population>("/api/population");

export const sendChat = (message: string, customerId: string | null) =>
  postJSON<ChatResponse>("/api/chat", { message, customer_id: customerId });

export const createSession = (apiKey: string) =>
  request<{ role: string }>("/api/session", {
    method: "POST",
    headers: buildHeaders({ "X-API-Key": apiKey }),
  });

export const deleteSession = () =>
  request<{ status: string }>("/api/session", {
    method: "DELETE",
    headers: buildHeaders(),
  });
