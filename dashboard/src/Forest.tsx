import type { MetricDiff } from "./api/client";
import { tone } from "./MetricTable";
import { f2, signed } from "./runs";
import { useTip, type Tip } from "./tooltip";

/** F1 and false alarms always; precision and recall only when their CI excludes 0. */
export const plotted = (m: MetricDiff) =>
  m.name.endsWith(" F1") || m.name === "false-alarm rate" || m.change !== "no clear difference";

/** Which verdicts a metric row is about: a rule id, or "safe" for false alarms. */
export const scopeOf = (m: MetricDiff) => (m.name === "false-alarm rate" ? "safe" : m.name.split(" ")[0]);

// axis from −1 to +1
const pos = (x: number) => Math.min(100, Math.max(0, (x + 1) * 50));

function metricTip(m: MetricDiff, labelA: string, labelB: string): Tip {
  const side = m.lo > 0 ? "above 0" : m.hi < 0 ? "below 0" : "includes 0";
  return {
    title: m.name,
    rows: [
      [`A · ${labelA}`, f2(m.a)],
      [`B · ${labelB}`, f2(m.b)],
      ["B − A", signed(m.diff)],
      ["95% CI", `${signed(m.lo)} to ${signed(m.hi)}`],
    ],
    note: `${m.change}: the CI is ${side}${m.higher_is_better ? "" : "; lower is better"}`,
  };
}

type Props = {
  metrics: MetricDiff[];
  labelA: string;
  labelB: string;
  scope: string;
  onScope: (scope: string) => void;
};

export function Forest({ metrics, labelA, labelB, scope, onScope }: Props) {
  const tip = useTip();
  const shown = metrics.filter(plotted);
  const hidden = metrics.length - shown.length;
  return (
    <div className="fp">
      <ul className="fr-list" aria-label="B − A per metric">
        {shown.map((m) => (
          <li key={m.name}>
            <button
              type="button"
              className={`fr ${tone(m)}${scope === scopeOf(m) ? " on" : ""}`}
              aria-pressed={scope === scopeOf(m)}
              onClick={() => onScope(scope === scopeOf(m) ? "" : scopeOf(m))}
              {...tip(metricTip(m, labelA, labelB))}
            >
              <span className="fm">{m.name}</span>
            <span className="ft">
                <i className="z" />
                <i className="ci" style={{ left: `${pos(m.lo)}%`, width: `${pos(m.hi) - pos(m.lo)}%` }} />
              <i className="pt0" style={{ left: `${pos(m.diff)}%` }} />
            </span>
              <span className="fv">{signed(m.diff)}</span>
            </button>
          </li>
        ))}
      </ul>
      <div className="fax" aria-hidden>
        <span />
        <div>
          <span>−1</span>
          <span>0</span>
          <span>+1</span>
        </div>
        <span />
      </div>
      {hidden > 0 && (
        <p className="mut fnote">
          {hidden} {hidden === 1 ? "metric" : "metrics"} with no clear difference {hidden === 1 ? "is" : "are"} only in
          the table.
        </p>
      )}
    </div>
  );
}
