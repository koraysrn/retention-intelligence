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
  if (status >= 500) return "The API server encountered an error. Please try again.";
  return detail || `Request failed with status ${status}.`;
}

async function request<T>(url: string, init: RequestInit = {}): Promise<T> {
  let resp: Response;
  try {
    resp = await fetch(url, { ...init, credentials: "same-origin" });
  } catch {
    throw new ApiError("Network error: the API server could not be reached.", 0);
  }
  if (!resp.ok) {
    let detail = "";
    try {
      const body = (await resp.json()) as { detail?: unknown };
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      // Non-JSON error response; keep the status-only message.
    }
    throw new ApiError(messageForStatus(resp.status, detail), resp.status);
  }
  return (await resp.json()) as T;
}

async function getJSON<T>(url: string): Promise<T> {
  return request<T>(url, { headers: { Accept: "application/json" } });
}

async function postJSON<T>(
  url: string,
  body: unknown,
  extraHeaders: Record<string, string> = {},
): Promise<T> {
  return request<T>(url, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
      ...extraHeaders,
    },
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
    headers: { Accept: "application/json", "X-API-Key": apiKey },
  });

export const deleteSession = () =>
  request<{ status: string }>("/api/session", {
    method: "DELETE",
    headers: { Accept: "application/json" },
  });
