import { afterEach, describe, expect, it, vi } from "vitest";
import { createSession, errorMessage, getSummary, isUnauthorized } from "../api";
import { cleanup } from "@testing-library/react";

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

describe("api client", () => {
  it("sends credentials and JSON headers on GET requests", async () => {
    const fetchMock = vi.fn(async () => jsonResponse({ available: true, total_customers: 3 }));
    vi.stubGlobal("fetch", fetchMock);
    const summary = await getSummary();
    expect(summary.available).toBe(true);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("/api/summary");
    expect(init.credentials).toBe("same-origin");
    const headers = init.headers as Record<string, string>;
    expect(headers.Accept).toBe("application/json");
    expect(headers["X-API-Key"]).toBeUndefined();
  });

  it("sends the API key only during session creation", async () => {
    const fetchMock = vi.fn(async () => jsonResponse({ role: "admin" }));
    vi.stubGlobal("fetch", fetchMock);
    const session = await createSession("secret-key");
    expect(session.role).toBe("admin");
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("/api/session");
    expect(init.method).toBe("POST");
    expect(init.credentials).toBe("same-origin");
    const headers = init.headers as Record<string, string>;
    expect(headers["X-API-Key"]).toBe("secret-key");
  });

  it("maps 401 responses to an authenticated error state", async () => {
    const fetchMock = vi.fn(async () => jsonResponse({ detail: "Invalid API key" }, 401));
    vi.stubGlobal("fetch", fetchMock);
    await expect(getSummary()).rejects.toMatchObject({
      status: 401,
      message: "Authentication failed: Invalid API key",
    });
    try {
      await getSummary();
      throw new Error("expected rejection");
    } catch (error) {
      expect(isUnauthorized(error)).toBe(true);
      expect(errorMessage(error, "fallback")).toContain("Invalid API key");
    }
  });

  it("returns user-facing messages for 401 and 429 statuses", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => jsonResponse({ detail: "Too many" }, 429)),
    );
    await expect(getSummary()).rejects.toThrow("Too many requests. Please wait and try again.");
  });
});
