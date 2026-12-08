import { useCallback, useState } from "react";

export type Pair = { a: string; b: string };

function read(): Pair {
  const q = new URLSearchParams(location.search);
  return { a: q.get("a") ?? "", b: q.get("b") ?? "" };
}

/** Runs A and B, kept in the URL so a comparison can be shared or reloaded. */
export function usePair(): [Pair, (next: Pair) => void] {
  const [pair, setPair] = useState(read);
  const set = useCallback((next: Pair) => {
    const q = new URLSearchParams(location.search);
    for (const k of ["a", "b"] as const) {
      if (next[k]) q.set(k, next[k]);
      else q.delete(k);
    }
    history.replaceState(null, "", `${location.pathname}${q.size ? `?${q}` : ""}`);
    setPair(next);
  }, []);
  return [pair, set];
}
