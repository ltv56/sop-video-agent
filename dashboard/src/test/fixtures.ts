import type { RunSummary } from "../api/client";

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
  run({ run_id: "eaa24f550cb5", method: "pipeline + recheck r1", false_alarms: 0.66, workers: 4 }),
];
