import { useCallback, useEffect, useState } from "react";
import type { FormEvent } from "react";
import { createSession, errorMessage, getInsights, getPopulation, getSummary, isUnauthorized } from "../api";
import type { Insight, Population, Summary } from "../types";

export function useDashboardData() {
  const [summary, setSummary] = useState<Summary | null>(null);
  const [insights, setInsights] = useState<Insight[]>([]);
  const [population, setPopulation] = useState<Population | null>(null);
  const [dashboardError, setDashboardError] = useState("");
  const [dashboardLoading, setDashboardLoading] = useState(true);
  const [authRequired, setAuthRequired] = useState(false);
  const [apiKeyInput, setApiKeyInput] = useState("");
  const [signingIn, setSigningIn] = useState(false);

  const loadDashboard = useCallback(async () => {
    setDashboardError("");
    setDashboardLoading(true);
    try {
      const [summaryRes, insightsRes, populationRes] = await Promise.all([
        getSummary(),
        getInsights(),
        getPopulation(),
      ]);
      setSummary(summaryRes);
      setInsights(insightsRes.insights ?? []);
      setPopulation(populationRes);
      setAuthRequired(false);
    } catch (err) {
      setAuthRequired(isUnauthorized(err));
      setDashboardError(errorMessage(err, "Failed to load dashboard data."));
    } finally {
      setDashboardLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadDashboard();
  }, [loadDashboard]);

  const signIn = async (e: FormEvent) => {
    e.preventDefault();
    const key = apiKeyInput.trim();
    if (!key) {
      setDashboardError("Please enter an API key.");
      return;
    }
    setSigningIn(true);
    setDashboardError("");
    try {
      await createSession(key);
      setApiKeyInput("");
      await loadDashboard();
    } catch (err) {
      setAuthRequired(true);
      setDashboardError(errorMessage(err, "Sign-in failed."));
    } finally {
      setSigningIn(false);
    }
  };

  return {
    summary,
    insights,
    population,
    dashboardError,
    dashboardLoading,
    authRequired,
    apiKeyInput,
    setApiKeyInput,
    signingIn,
    loadDashboard,
    signIn,
    setAuthRequired,
  };
}
