import { useMemo } from "react";
import { useRuns } from "./api/client";
import { RunList } from "./RunList";
import { runLabels } from "./runs";

export function App() {
  const runs = useRuns();
  const labels = useMemo(() => runLabels(runs.data ?? []), [runs.data]);
  return (
    <div className="app">
      <header className="bar">
        <span className="logo">sva</span>
        <nav className="nav">
          <span className="on">Compare</span>
        </nav>
      </header>
      <div className="body">
        <aside className="side">
          <div className="sh">
            <span>Runs · {runs.data?.length ?? 0}</span>
          </div>
          {runs.isPending && <p className="state">Loading runs…</p>}
          {runs.isError && <p className="state err">Could not load runs. Is the API running on :8000?</p>}
          {runs.data && <RunList runs={runs.data} labels={labels} />}
        </aside>
        <main className="main">
          <div className="empty">
            <b>Pick two runs to compare</b>
            <span>Hover a run to see its scores.</span>
          </div>
        </main>
      </div>
    </div>
  );
}
