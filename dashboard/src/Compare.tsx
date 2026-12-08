import { useCompare } from "./api/client";
import { MetricTable } from "./MetricTable";
import type { Pair } from "./pair";

export function Compare({ pair, labels }: { pair: Pair; labels: Map<string, string> }) {
  const cmp = useCompare(pair.a, pair.b);
  if (!pair.a || !pair.b) return <Empty title="Pick two runs to compare" note="Choose A and B at the top." />;
  if (pair.a === pair.b) return <Empty title="Pick two different runs" note="A and B are the same run." />;
  if (cmp.isError) return <Empty title="Cannot compare these runs" note={cmp.error.message} />;
  if (!cmp.data) return <Empty title="Comparing…" note="The bootstrap takes a few seconds the first time." />;
  const c = cmp.data;
  return (
    <section className="cmp">
      <div className="hd">
        <b>B − A</b>
        <span className="mut">
          95% CI, resampling {c.resampled_units} {c.resampled}
        </span>
      </div>
      <p className="mut">Changed: {c.changed.length ? c.changed.join("; ") : "nothing recorded"}</p>
      <MetricTable metrics={c.metrics} labelA={labels.get(c.a) ?? c.a} labelB={labels.get(c.b) ?? c.b} />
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
