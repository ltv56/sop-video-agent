import { useState } from "react";
import { frameUrl, type Zones } from "./api/client";
import { useTip } from "./tooltip";

const W = 100;
const H = 56.25; // frames are 16:9

type Props = { clip: string; duration: number; zones: Zones };

/** The frame at time t with the R1 zone and the feet a detector found, which are sampled once a second. */
export function ZoneView({ clip, duration, zones }: Props) {
  const tip = useTip();
  const last = Math.floor(duration * 2) / 2;
  const [t, setT] = useState(0);
  const seen = Math.floor(t);
  const rule = Object.keys(zones.zones)[0] ?? "";
  const feet = zones.people.filter((p) => p.t === seen);
  return (
    <div className="zv">
      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={`Frame with the ${rule} zone and people's feet`}
        className="zf"
      >
        <image href={frameUrl(clip, t, 960)} width={W} height={H} />
        {zones.zones[rule] && (
          <polygon points={zones.zones[rule].map(([x, y]) => `${x * W},${y * H}`).join(" ")} className="zone" />
        )}
        {feet.map((p, i) => (
          <circle
            key={i}
            cx={p.x * W}
            cy={p.y * H}
            r={1.1}
            className={p.inside ? "foot in" : "foot out"}
            {...tip({
              title: p.inside ? "In the zone" : "Outside the zone",
              rows: [
                ["time", `${p.t.toFixed(0)} s`],
                ["detector score", p.score.toFixed(2)],
              ],
            })}
          />
        ))}
      </svg>
      <label className="tm">
        <span>Time</span>
        <input
          type="range"
          aria-label="Time"
          min={0}
          max={last}
          step={0.5}
          value={t}
          onChange={(e) => setT(Number(e.target.value))}
        />
        <span className="mut">{t.toFixed(1)} s</span>
      </label>
    </div>
  );
}
