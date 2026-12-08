import type { RunSummary } from "./api/client";

type Setting = "max_side" | "prompt_version" | "model";

const SETTINGS: [Setting, (v: string | number) => string][] = [
  ["max_side", (v) => `${v} px`],
  ["prompt_version", (v) => `prompt ${v}`],
  ["model", (v) => String(v).split("/").pop() ?? String(v)],
];

function mostCommon(runs: RunSummary[], key: Setting): string | number {
  const counts = new Map<string | number, number>();
  for (const r of runs) counts.set(r[key], (counts.get(r[key]) ?? 0) + 1);
  return [...counts].sort((a, b) => b[1] - a[1])[0][0];
}

/** Method name per run, plus the settings where it differs from most runs. */
export function runLabels(runs: RunSummary[]): Map<string, string> {
  const common = SETTINGS.map(([key]) => (runs.length ? mostCommon(runs, key) : ""));
  return new Map(
    runs.map((r) => {
      const extra = SETTINGS.filter(([key], i) => r[key] !== common[i]).map(([key, fmt]) => fmt(r[key]));
      return [r.run_id, [r.method, ...extra].join(" · ")];
    }),
  );
}

export const shortId = (id: string) => id.slice(0, 7);
export const f2 = (x: number) => x.toFixed(2);
export function signed(x: number) {
  const r = Math.round(x * 100) / 100;
  return `${r > 0 ? "+" : r < 0 ? "−" : ""}${Math.abs(r).toFixed(2)}`;
}
