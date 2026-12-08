import { useState } from "react";
import { useCompare } from "./api/client";
import { Forest } from "./Forest";
import { MetricTable } from "./MetricTable";
import type { Pair } from "./pair";

export function Compare({ pair, labels }: { pair: Pair; labels: Map<string, string> }) {
  const cmp = useCompare(pair.a, pair.b);
  const [view, setView] = useState<"chart" | "table">("chart");
  if (!pair.a || !pair.b) return <Empty title="Pick two runs to compare" note="Choose A and B at the top." />;
  if (pair.a === pair.b) return <Empty title="Pick two different runs" note="A and B are the same run." />;
  if (cmp.isError) return <Empty title="Cannot compare these runs" note={cmp.error.message} />;
  if (!cmp.data) return <Empty title="Comparing…" note="The bootstrap takes a few seconds the first time." />;
  const c = cmp.data;
  const labelA = labels.get(c.a) ?? c.a;
  const labelB = labels.get(c.b) ?? c.b;
  return (
    <section className="cmp">
      <div className="hd">
        <b>B − A</b>
        <span className="mut">
          95% CI, resampling {c.resampled_units} {c.resampled}
        </span>
        <span className="sp" />
        <span className="lg" aria-hidden>
          <span>
            <i className="better" />
            better
          </span>
          <span>
            <i className="worse" />
            worse
          </span>
          <span>
            <i />
            no clear difference
          </span>
        </span>
        <span className="seg" role="group" aria-label="Chart or table">
          {(["chart", "table"] as const).map((v) => (
            <button key={v} type="button" aria-pressed={view === v} onClick={() => setView(v)}>
              {v === "chart" ? "Chart" : "Table"}
            </button>
          ))}
        </span>
      </div>
      <p className="mut">Changed: {c.changed.length ? c.changed.join("; ") : "nothing recorded"}</p>
      {view === "chart" ? (
        <Forest metrics={c.metrics} labelA={labelA} labelB={labelB} />
      ) : (
        <MetricTable metrics={c.metrics} labelA={labelA} labelB={labelB} />
      )}
    </section>
  );
}

function Empty({ title, note }: { title: string; note: string }) {
  return (
    <div className="empty">
      <b>{title}</b>
      <span>{note}</span>
    </div>
  );
}
