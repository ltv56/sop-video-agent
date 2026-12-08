import { useMemo } from "react";
import { useRuns } from "./api/client";
import { Compare } from "./Compare";
import { usePair, useParam } from "./pair";
import { Pickers } from "./Pickers";
import { RunList } from "./RunList";
import { runLabels } from "./runs";

export function App() {
  const runs = useRuns();
  const labels = useMemo(() => runLabels(runs.data ?? []), [runs.data]);
  const [pair, setPair] = usePair();
  const [clip, setClip] = useParam("clip");
  const open = Boolean(clip && pair.a && pair.b && pair.a !== pair.b);
  return (
    <div className={open ? "app open" : "app"}>
      <header className="bar">
        <span className="logo">sva</span>
        <nav className="nav">
          <span className="on">Compare</span>
        </nav>
        {runs.data && <Pickers runs={runs.data} labels={labels} pair={pair} onChange={setPair} />}
      </header>
      <div className="body">
        {!open && (
          <aside className="side">
            <div className="sh">
              <span>Runs · {runs.data?.length ?? 0}</span>
            </div>
            {runs.isPending && <p className="state">Loading runs…</p>}
            {runs.isError && <p className="state err">Could not load runs. Is the API running on :8000?</p>}
            {runs.data && <RunList runs={runs.data} labels={labels} pair={pair} />}
          </aside>
        )}
        <main className="main">
          <Compare pair={pair} labels={labels} clip={clip} onClip={setClip} />
        </main>
      </div>
    </div>
  );
}
