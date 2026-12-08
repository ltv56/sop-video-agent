import type { Verdict } from "./api/client";
import { useTip, type Tip } from "./tooltip";
import { opens } from "./opens";

type Props = {
  all: Verdict[];
  shown: Verdict[];
  clip: string;
  onClip: (clip: string) => void;
  tipOf: (v: Verdict) => Tip;
};

/** Rows are classes, grouped by rule with the violation class first; columns are rules. */
function layout(all: Verdict[]) {
  const rules = [...new Set(all.map((v) => v.rule))].sort();
  const byLabel = new Map<string, { rule: string; violation: boolean }>();
  for (const v of all) {
    const cur = byLabel.get(v.label);
    byLabel.set(v.label, {
      rule: cur && cur.rule < v.rule ? cur.rule : v.rule,
      violation: (cur?.violation ?? false) || v.truth,
    });
  }
  const labels = [...byLabel]
    .sort(
      ([la, a], [lb, b]) =>
        a.rule.localeCompare(b.rule) ||
        Number(b.violation) - Number(a.violation) ||
        la.localeCompare(lb),
    )
    .map(([label]) => label);
  return { rules, labels };
}

export function VerdictGrid({ all, shown, clip, onClip, tipOf }: Props) {
  const tip = useTip();
  const { rules, labels } = layout(all);
  return (
    <table className="wf" aria-label="Changed verdicts by class and rule">
      <thead>
        <tr>
          <th />
          {rules.map((r) => (
            <th key={r}>{r}</th>
          ))}
        </tr>
      </thead>
      <tbody>
        {labels.map((label) => (
          <tr key={label}>
            <th scope="row" title={label}>
              {label}
            </th>
            {rules.map((rule) => (
              <td key={rule}>
                {shown
                  .filter((v) => v.label === label && v.rule === rule)
                  .map((v) => (
                    <i
                      key={v.clip_id}
                      className={`sq ${v.status}${v.clip_id === clip ? " on" : ""}`}
                      aria-label={`${v.clip_id}, ${v.status}`}
                      aria-current={v.clip_id === clip}
                      {...tip(tipOf(v))}
                      {...opens(v.clip_id, onClip)}
                    />
                  ))}
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}
