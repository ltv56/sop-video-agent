import { useEffect, useRef, useState } from "react";
import { frameUrl, useVerdicts, type Verdict } from "./api/client";
import { Drawer } from "./Drawer";
import { opens } from "./opens";
import type { Pair } from "./pair";
import { VerdictGrid } from "./VerdictGrid";
import { useTip, type Tip } from "./tooltip";

type Filter = "" | "fixed" | "broke";
const FILTERS: [Filter, string][] = [
  ["", "All"],
  ["fixed", "Fixed"],
  ["broke", "Broke"],
];

const said = (flagged: boolean) => (flagged ? "flagged" : "not flagged");
const mid = (v: Verdict) => Math.round(v.duration_s * 5) / 10;

function verdictTip(v: Verdict, labelA: string, labelB: string): Tip {
  return {
    title: `${v.clip_id} · ${v.rule}`,
    img: frameUrl(v.clip_id, mid(v), 320),
    rows: [
      ["class", v.label],
      ["truth", v.truth ? "violation" : "no violation"],
      [`A · ${labelA}`, said(v.a)],
      [`B · ${labelB}`, said(v.b)],
    ],
    note: v.status === "fixed" ? "B fixed it" : "B broke it",
  };
}

/** A fixed-size slot, so rows keep their layout when the dataset (and so the picture) is missing. */
function Thumb({ src }: { src: string }) {
  const [failed, setFailed] = useState(false);
  return (
    <span className="th">
      {!failed && <img src={src} alt="" loading="lazy" onError={() => setFailed(true)} />}
    </span>
  );
}

export const Icon = ({ status }: { status: Verdict["status"] }) => (
  <i className={`ic ${status}`} aria-label={status}>
    {status === "fixed" ? "✓" : "✕"}
  </i>
);

type Props = {
  pair: Pair;
  labelA: string;
  labelB: string;
  scope: string;
  onScope: (scope: string) => void;
  clip: string;
  onClip: (clip: string) => void;
};

const inScope = (v: Verdict, scope: string) => !scope || (scope === "safe" ? !v.truth : v.rule === scope);

export function Verdicts({ pair, labelA, labelB, scope, onScope, clip, onClip }: Props) {
  const verdicts = useVerdicts(pair.a, pair.b);
  const [filter, setFilter] = useState<Filter>("");
  const [view, setView] = useState<"list" | "grid">("list");
  const tip = useTip();
  const listRef = useRef<HTMLUListElement>(null);
  useEffect(() => {
    listRef.current?.querySelector("[aria-current=true]")?.scrollIntoView?.({ block: "nearest" });
  }, [clip]);
  if (verdicts.isError) return <p className="state err">Could not load verdicts: {verdicts.error.message}</p>;
  if (!verdicts.data) return <p className="state">Loading verdicts…</p>;
  const all = verdicts.data.filter((v) => inScope(v, scope));
  const count = (f: Filter) => (f ? all.filter((v) => v.status === f).length : all.length);
  const shown = filter ? all.filter((v) => v.status === filter) : all;
  const order = [...new Set(shown.map((v) => v.clip_id))];
  return (
    <>
      <section className="vs">
        <div className="hd">
          <b>Changed verdicts</b>
          {scope && (
            <span className="chip">
              {scope === "safe" ? "safe clips" : scope}
              <button type="button" aria-label="Show all rules" onClick={() => onScope("")}>
                ×
              </button>
            </span>
          )}
          <span className="seg" role="group" aria-label="List or grid">
            {(["list", "grid"] as const).map((v) => (
              <button key={v} type="button" aria-pressed={view === v} onClick={() => setView(v)}>
                {v === "list" ? "List" : "Grid"}
              </button>
            ))}
          </span>
          <span className="sp" />
          <span className="seg" role="group" aria-label="Filter verdicts">
            {FILTERS.map(([f, name]) => (
              <button key={name} type="button" aria-pressed={filter === f} onClick={() => setFilter(f)}>
                {f && <Icon status={f} />}
                {name}
                <small>{count(f)}</small>
              </button>
            ))}
          </span>
        </div>
        {all.length === 0 ? (
          <p className="state">A and B agree on every clip and rule.</p>
        ) : view === "grid" ? (
          <div className="scroll">
            <VerdictGrid
              all={verdicts.data}
              shown={shown}
              clip={clip}
              onClip={onClip}
              tipOf={(v) => verdictTip(v, labelA, labelB)}
            />
          </div>
        ) : (
          <ul className="dl" aria-label="Changed verdicts" ref={listRef}>
            {shown.map((v) => (
              <li
                key={`${v.clip_id} ${v.rule}`}
                className={v.clip_id === clip ? "dr on" : "dr"}
                aria-current={v.clip_id === clip}
                {...tip(verdictTip(v, labelA, labelB))}
                {...opens(v.clip_id, onClip)}
              >
                {/* first frame: a later one decodes from the start of the clip, ~1 s each */}
              <Thumb src={frameUrl(v.clip_id, 0, 96)} />
              <span className="cid">{v.clip_id}</span>
                <span className="cls">{v.label}</span>
                <span className="rb">{v.rule}</span>
                <Icon status={v.status} />
              </li>
            ))}
          </ul>
        )}
      </section>
      {clip && <Drawer pair={pair} clip={clip} order={order} labelA={labelA} labelB={labelB} onClip={onClip} />}
    </>
  );
}
