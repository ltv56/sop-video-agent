import { useEffect, useState } from "react";
import { frameUrl, useClip, useZones, type ClipDetail } from "./api/client";
import { useParam, type Pair } from "./pair";
import { useTip } from "./tooltip";
import { ZoneView } from "./ZoneView";

type Props = {
  pair: Pair;
  clip: string;
  order: string[];
  labelA: string;
  labelB: string;
  onClip: (clip: string) => void;
};

const FRAMES = 6;
const said = (v: boolean) => (v ? "flagged" : "not flagged");
const typing = (t: EventTarget | null) => t instanceof HTMLElement && t.closest("input, select, textarea") !== null;

export function Drawer({ pair, clip, order, labelA, labelB, onClip }: Props) {
  const detail = useClip(pair.a, pair.b, clip);
  const at = order.indexOf(clip);
  const prev = at > 0 ? order[at - 1] : "";
  const next = at >= 0 && at < order.length - 1 ? order[at + 1] : "";

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClip("");
      else if (typing(e.target)) return;
      else if (e.key === "ArrowDown" && next) onClip(next);
      else if (e.key === "ArrowUp" && prev) onClip(prev);
      else return;
      e.preventDefault();
    };
    addEventListener("keydown", onKey);
    return () => removeEventListener("keydown", onKey);
  }, [next, prev, onClip]);

  const d = detail.data;
  const zones = useZones(clip).data;
  const hasZones = Boolean(zones && zones.people.length);
  const [tab, setTab] = useParam("tab");
  const shown = tab === "2d" && hasZones ? "2d" : "overview";
  return (
    <section className="drawer" aria-label={`Clip ${clip}`}>
      <div className="dh">
        <div className="tt">
          <b>{clip}</b>
          <span className="mut">{d ? `${d.label} · ${d.duration_s.toFixed(1)} s` : "…"}</span>
        </div>
        <span className="sp" />
        <button type="button" className="ib" aria-label="Previous clip" disabled={!prev} onClick={() => onClip(prev)}>
          ‹
        </button>
        <button type="button" className="ib" aria-label="Next clip" disabled={!next} onClick={() => onClip(next)}>
          ›
        </button>
        <button type="button" className="ib" aria-label="Close" onClick={() => onClip("")}>
          ✕
        </button>
      </div>
      <Tabs tab={shown} onTab={(t) => setTab(t === "overview" ? "" : t)} hasZones={hasZones} />
      {detail.isError && <p className="state err">Could not load the clip: {detail.error.message}</p>}
      {d && (
        <div className="db">
          {shown === "2d" && zones ? (
            <ZoneView key={clip} clip={clip} duration={d.duration_s} zones={zones} />
          ) : (
            <>
              <Film clip={d} />
              <Answers clip={d} labelA={labelA} labelB={labelB} />
            </>
          )}
        </div>
      )}
    </section>
  );
}

function Film({ clip }: { clip: ClipDetail }) {
  const tip = useTip();
  const [missing, setMissing] = useState(false);
  const times = Array.from({ length: FRAMES }, (_, i) => Math.round(((i + 0.5) * clip.duration_s * 10) / FRAMES) / 10);
  if (missing) return <p className="state">Frames need the local dataset in data/behaviours.</p>;
  return (
    <div className="film">
      {times.map((t) => (
        <img
          key={t}
          src={frameUrl(clip.clip_id, t, 320)}
          alt={`frame at ${t} s`}
          loading="lazy"
          onError={() => setMissing(true)}
          {...tip({ title: `${t.toFixed(1)} s`, img: frameUrl(clip.clip_id, t, 320) })}
        />
      ))}
    </div>
  );
}

function Answers({ clip, labelA, labelB }: { clip: ClipDetail; labelA: string; labelB: string }) {
  const tip = useTip();
  return (
    <ul className="ans" aria-label="Answers per rule">
      {clip.rules.map((r) => {
        const right = (v: boolean) => r.truth === null || v === r.truth;
        const changed = right(r.a.violation) !== right(r.b.violation);
        return (
          <li
            key={r.rule}
            className={changed ? "chg" : ""}
            {...tip({
              title: r.rule,
              rows: [
                ["truth", r.truth === null ? "not scored" : r.truth ? "violation" : "no violation"],
                [`A · ${labelA}`, `${said(r.a.violation)}, ${r.a.latency_s.toFixed(1)} s`],
                [`B · ${labelB}`, `${said(r.b.violation)}, ${r.b.latency_s.toFixed(1)} s`],
              ],
            })}
          >
            <span className="rb">{r.rule}</span>
            <span className="tr">{r.truth === null ? "–" : r.truth ? "violation" : "safe"}</span>
            <Said who="A" right={right(r.a.violation)} v={r.a.violation} />
            <Said who="B" right={right(r.b.violation)} v={r.b.violation} />
            {changed && (
              <div className="ex">
                <p>
                  <b>A</b> {r.a.explanation}
                </p>
                <p>
                  <b>B</b> {r.b.explanation}
                </p>
              </div>
            )}
          </li>
        );
      })}
    </ul>
  );
}

function Said({ who, right, v }: { who: string; right: boolean; v: boolean }) {
  return (
    <span className={`sd ${right ? "ok" : "bad"}`}>
      {who} {right ? "✓" : "✕"} <span className="mut">{said(v)}</span>
    </span>
  );
}

type TabsProps = { tab: "overview" | "2d"; onTab: (t: "overview" | "2d") => void; hasZones: boolean };

function Tabs({ tab, onTab, hasZones }: TabsProps) {
  const tip = useTip();
  const tabs = [
    ["overview", "Overview", true],
    ["2d", "2D zone", hasZones],
  ] as const;
  return (
    <div className="tabs" role="tablist">
      {tabs.map(([id, name, on]) => (
        <button
          key={id}
          type="button"
          role="tab"
          aria-selected={tab === id}
          aria-disabled={!on}
          onClick={() => on && onTab(id)}
          {...(on ? {} : tip({ title: name, note: "No zones run has this clip, so there are no feet to draw." }))}
        >
          {name}
        </button>
      ))}
    </div>
  );
}
