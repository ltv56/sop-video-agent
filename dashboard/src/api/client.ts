import { useQuery } from "@tanstack/react-query";
import createClient from "openapi-fetch";
import type { components, paths } from "./schema";

export type RunSummary = components["schemas"]["RunSummary"];

const api = createClient<paths>({
  baseUrl: window.location.origin,
  // look up fetch per call so tests can stub it
  fetch: (req) => globalThis.fetch(req),
});

export function useRuns() {
  return useQuery({
    queryKey: ["runs"],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/runs");
      if (error || !data) throw new Error("could not load runs");
      return data;
    },
  });
}

export type Comparison = components["schemas"]["Comparison"];
export type MetricDiff = components["schemas"]["MetricDiff"];

const detail = (error: unknown) =>
  error && typeof error === "object" && "detail" in error && typeof error.detail === "string"
    ? error.detail
    : "the API did not answer";

export function useCompare(a: string, b: string) {
  return useQuery({
    queryKey: ["compare", a, b],
    enabled: Boolean(a && b && a !== b),
    queryFn: async () => {
      const { data, error } = await api.GET("/api/compare", { params: { query: { a, b } } });
      if (error || !data) throw new Error(detail(error));
      return data;
    },
  });
}

export type Verdict = components["schemas"]["Verdict"];

export function useVerdicts(a: string, b: string) {
  return useQuery({
    queryKey: ["verdicts", a, b],
    enabled: Boolean(a && b && a !== b),
    queryFn: async () => {
      const { data, error } = await api.GET("/api/verdicts", { params: { query: { a, b } } });
      if (error || !data) throw new Error(detail(error));
      return data;
    },
  });
}

export type ClipDetail = components["schemas"]["ClipDetail"];

export function useClip(a: string, b: string, clip: string) {
  return useQuery({
    queryKey: ["clip", a, b, clip],
    enabled: Boolean(a && b && clip),
    queryFn: async () => {
      const { data, error } = await api.GET("/api/clip", { params: { query: { a, b, clip } } });
      if (error || !data) throw new Error(detail(error));
      return data;
    },
  });
}

export const frameUrl = (clip: string, t: number, w: number) =>
  `/api/frame?${new URLSearchParams({ clip, t: String(t), w: String(w) })}`;

export type Zones = components["schemas"]["Zones"];

export function useZones(clip: string) {
  return useQuery({
    queryKey: ["zones", clip],
    enabled: Boolean(clip),
    queryFn: async () => {
      const { data, error } = await api.GET("/api/zones", { params: { query: { clip } } });
      if (error || !data) throw new Error(detail(error));
      return data;
    },
  });
}
