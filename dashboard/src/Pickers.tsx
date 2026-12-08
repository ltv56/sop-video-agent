import type { RunSummary } from "./api/client";
import type { Pair } from "./pair";

type Props = { runs: RunSummary[]; labels: Map<string, string>; pair: Pair; onChange: (p: Pair) => void };

export function Pickers({ runs, labels, pair, onChange }: Props) {
  const pick = (k: keyof Pair) => (
    <label className={`pick ${k}`}>
      <span className="ab">{k.toUpperCase()}</span>
      <select
        aria-label={`Run ${k.toUpperCase()}`}
        value={pair[k]}
        onChange={(e) => onChange({ ...pair, [k]: e.target.value })}
      >
        <option value="">Pick a run</option>
        {runs.map((r) => (
          <option key={r.run_id} value={r.run_id}>
            {labels.get(r.run_id) ?? r.method}
          </option>
        ))}
      </select>
    </label>
  );
  return (
    <div className="pickers">
      {pick("a")}
      <button
        type="button"
        className="swap"
        aria-label="Swap A and B"
        title="Swap A and B"
        onClick={() => onChange({ a: pair.b, b: pair.a })}
      >
        ⇄
      </button>
      {pick("b")}
    </div>
  );
}
