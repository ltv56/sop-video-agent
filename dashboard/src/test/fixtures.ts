import type { RunSummary } from "../api/client";
import type { components } from "../api/schema";

export function run(over: Partial<RunSummary> = {}): RunSummary {
  return {
    run_id: "ac4903320342",
    method: "pipeline",
    model: "Qwen/Qwen2.5-VL-7B-Instruct-AWQ",
    prompt_version: "v1",
    max_side: 1024,
    split: "dev",
    units: 158,
    unit: "videos",
    f1: [
      { rule: "R1", f1: 0.35 },
      { rule: "R2", f1: 0.19 },
    ],
    mean_f1: 0.27,
    false_alarms: 0.92,
    latency_p50_s: 30.4,
    workers: 1,
    ...over,
  };
}

export const RUNS = [
  run({ run_id: "17b0004b34d4", max_side: 640 }),
  run(),
  run({ run_id: "aa5fa8451224", prompt_version: "v3" }),
  run({ run_id: "eaa24f550cb5", method: "pipeline + recheck r1", mean_f1: 0.42, false_alarms: 0.66, workers: 4 }),
];

type Comparison = components["schemas"]["Comparison"];
type MetricDiff = components["schemas"]["MetricDiff"];

const metric = (name: string, a: number, b: number, lo: number, hi: number, change: MetricDiff["change"]) => ({
  name,
  a,
  b,
  diff: b - a,
  lo,
  hi,
  change,
  higher_is_better: name !== "false-alarm rate",
});

export const COMPARE: Comparison = {
  a: "ac4903320342",
  b: "eaa24f550cb5",
  units: 158,
  unit: "videos",
  resampled: "recordings",
  resampled_units: 134,
  boot_n: 1000,
  seed: 0,
  changed: ["recheck none → r1", "workers 1 → 4"],
  metrics: [
    metric("R1 precision", 0.21, 0.26, -0.01, 0.11, "no clear difference"),
    metric("R1 recall", 1, 0.76, -0.42, -0.09, "worse"),
    metric("R1 F1", 0.35, 0.39, -0.04, 0.12, "no clear difference"),
    metric("R2 F1", 0.19, 0.26, 0.01, 0.12, "better"),
    metric("false-alarm rate", 0.92, 0.66, -0.35, -0.18, "better"),
  ],
};

type Verdict = components["schemas"]["Verdict"];

export const VERDICTS: Verdict[] = [
  { clip_id: "0_tr55", label: "Safe Walkway Violation", duration_s: 6, rule: "R1", truth: true, a: true, b: false, status: "broke" },
  { clip_id: "2_tr112", label: "Safe Walkway", duration_s: 7.3, rule: "R1", truth: false, a: true, b: false, status: "fixed" },
  { clip_id: "4_tr9", label: "Closed Panel Cover", duration_s: 9, rule: "R3", truth: false, a: true, b: false, status: "fixed" },
];

type ClipDetail = components["schemas"]["ClipDetail"];

const answer = (violation: boolean, explanation: string) => ({
  violation,
  start_s: null,
  end_s: null,
  explanation,
  latency_s: 20,
  calls: 1,
});

export function clipDetail(clip_id: string): ClipDetail {
  const v = VERDICTS.find((x) => x.clip_id === clip_id)!;
  return {
    clip_id,
    label: v.label,
    duration_s: 6,
    camera: "",
    rules: [
      { rule: v.rule, truth: v.truth, a: answer(v.a, `A on ${clip_id}`), b: answer(v.b, `B on ${clip_id}`) },
      { rule: "R2", truth: false, a: answer(false, "no one at the panel"), b: answer(false, "no one at the panel") },
    ],
  };
}

type Zones = components["schemas"]["Zones"];

export const ZONES: Zones = {
  run_id: "5885b7789291",
  camera: "aisle-wide",
  zones: { R1: [[0.6, 1], [0.7, 0.3], [0.9, 1]] },
  people: [
    { rule: "R1", t: 0, x: 0.78, y: 0.38, score: 0.99, inside: true },
    { rule: "R1", t: 0, x: 0.64, y: 0.99, score: 0.95, inside: true },
    { rule: "R1", t: 1, x: 0.8, y: 0.37, score: 0.74, inside: false },
    { rule: "R1", t: 2, x: 0.77, y: 0.37, score: 0.99, inside: true },
  ],
};
export const NO_ZONES: Zones = { run_id: "", camera: "", zones: {}, people: [] };
