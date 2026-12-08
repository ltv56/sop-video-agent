import { useState } from "react";
import { useCompare, type Comparison } from "./api/client";
import { Forest } from "./Forest";
import { MetricTable } from "./MetricTable";
import type { Pair } from "./pair";
import { Verdicts } from "./Verdicts";

type Props = { pair: Pair; labels: Map<string, string>; clip: string; onClip: (clip: string) => void };

export function Compare({ pair, labels, clip, onClip }: Props) {
  if (!pair.a || !pair.b) return <Empty title="Pick two runs to compare" note="Choose A and B at the top." />;
  if (pair.a === pair.b) return <Empty title="Pick two different runs" note="A and B are the same run." />;
  const labelA = labels.get(pair.a) ?? pair.a;
  const labelB = labels.get(pair.b) ?? pair.b;
  return <Panels pair={pair} labelA={labelA} labelB={labelB} clip={clip} onClip={onClip} />;
}

type PanelProps = { pair: Pair; labelA: string; labelB: string };

function Panels({ clip, onClip, ...props }: PanelProps & { clip: string; onClip: (clip: string) => void }) {
  const [scope, setScope] = useState("");
  return (
    <div className={clip ? "split open" : "split"}>
      <Metrics {...props} scope={scope} onScope={setScope} />
      <Verdicts {...props} scope={scope} onScope={setScope} clip={clip} onClip={onClip} />
    </div>
  );
}

type Scoped = { scope: string; onScope: (scope: string) => void };

function Metrics({ pair, labelA, labelB, scope, onScope }: PanelProps & Scoped) {
  const cmp = useCompare(pair.a, pair.b);
  const [view, setView] = useState<"chart" | "table">("chart");
  if (cmp.isError) return <Empty title="Cannot compare these runs" note={cmp.error.message} />;
  if (!cmp.data) return <p className="state">Comparing… the bootstrap takes a few seconds the first time.</p>;
  const c: Comparison = cmp.data;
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
        <Forest metrics={c.metrics} labelA={labelA} labelB={labelB} scope={scope} onScope={onScope} />
      ) : (
        <MetricTable metrics={c.metrics} labelA={labelA} labelB={labelB} />
      )}
    </section>
  );
}

export function Empty({ title, note }: { title: string; note: string }) {
  return (
    <div className="empty">
      <b>{title}</b>
      <span>{note}</span>
    </div>
  );
}
