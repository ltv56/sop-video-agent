import type { MetricDiff } from "./api/client";
import { f2, signed } from "./runs";

export const tone = (m: MetricDiff) => (m.change === "no clear difference" ? "none" : m.change);

type Props = { metrics: MetricDiff[]; labelA: string; labelB: string };

export function MetricTable({ metrics, labelA, labelB }: Props) {
  return (
    <table className="mt">
      <thead>
        <tr>
          <th>Metric</th>
          <th>A · {labelA}</th>
          <th>B · {labelB}</th>
          <th>B − A</th>
          <th>95% CI</th>
        </tr>
      </thead>
      <tbody>
        {metrics.map((m) => (
          <tr key={m.name} className={tone(m)}>
            <td>{m.name}</td>
            <td>{f2(m.a)}</td>
            <td>{f2(m.b)}</td>
            <td className="d">{signed(m.diff)}</td>
            <td className="mut">
              {signed(m.lo)} to {signed(m.hi)}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
