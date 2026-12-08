import type { RunSummary } from "./api/client";
import { shortId } from "./runs";

export function RunList({ runs }: { runs: RunSummary[] }) {
  return (
    <ul className="runs">
      {runs.map((run) => (
        <li key={run.run_id} className="run">
          <span className="nm">{run.method}</span>
          <span className="rid">{shortId(run.run_id)}</span>
        </li>
      ))}
    </ul>
  );
}
