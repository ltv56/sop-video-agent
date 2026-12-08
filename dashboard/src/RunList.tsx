import type { RunSummary } from "./api/client";
import type { Pair } from "./pair";
import { f2 } from "./runs";
import { useTip, type Tip } from "./tooltip";

function runTip(run: RunSummary, label: string): Tip {
  const parallel = run.workers > 1 ? `, ${run.workers} in parallel` : "";
  return {
    title: label,
    rows: [
      ["run", run.run_id],
      [run.unit, `${run.units} ${run.split}`],
      ["mean F1", f2(run.mean_f1)],
      ["F1 per rule", run.f1.map((r) => short(r.f1)).join(" ")],
      ["false alarms", f2(run.false_alarms)],
      ["latency p50", `${run.latency_p50_s.toFixed(1)} s${parallel}`],
    ],
  };
}

type Props = { runs: RunSummary[]; labels: Map<string, string>; pair: Pair };

const short = (x: number) => f2(x).replace(/^0/, "");

export function RunList({ runs, labels, pair }: Props) {
  const tip = useTip();
  return (
    <ul className="runs" aria-label="Runs">
      {runs.map((run) => {
        const label = labels.get(run.run_id) ?? run.method;
        const mark = run.run_id === pair.a ? "A" : run.run_id === pair.b ? "B" : "";
        return (
          <li
            key={run.run_id}
            className={mark ? `run is-${mark.toLowerCase()}` : "run"}
            aria-label={`${mark ? `${mark} ` : ""}${label}, mean F1 ${short(run.mean_f1)}`}
            {...tip(runTip(run, label))}
          >
            <span className="ab">{mark}</span>
            <span className="nm">{label}</span>
            <span className="mf">{short(run.mean_f1)}</span>
          </li>
        );
      })}
    </ul>
  );
}
