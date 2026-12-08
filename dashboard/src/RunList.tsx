import type { RunSummary } from "./api/client";
import { f2, shortId } from "./runs";
import { useTip, type Tip } from "./tooltip";

function runTip(run: RunSummary, label: string): Tip {
  const parallel = run.workers > 1 ? `, ${run.workers} in parallel` : "";
  return {
    title: label,
    rows: [
      ["run", run.run_id],
      [run.unit, `${run.units} ${run.split}`],
      ["mean F1", f2(run.mean_f1)],
      ["F1 per rule", run.f1.map((r) => f2(r.f1).replace(/^0/, "")).join(" ")],
      ["false alarms", f2(run.false_alarms)],
      ["latency p50", `${run.latency_p50_s.toFixed(1)} s${parallel}`],
    ],
  };
}

export function RunList({ runs, labels }: { runs: RunSummary[]; labels: Map<string, string> }) {
  const tip = useTip();
  return (
    <ul className="runs">
      {runs.map((run) => {
        const label = labels.get(run.run_id) ?? run.method;
        return (
          <li key={run.run_id} className="run" {...tip(runTip(run, label))}>
            <span className="nm">{label}</span>
            <span className="rid">{shortId(run.run_id)}</span>
          </li>
        );
      })}
    </ul>
  );
}
