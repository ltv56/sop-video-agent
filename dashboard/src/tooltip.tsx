import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type FocusEvent,
  type PointerEvent,
  type ReactNode,
} from "react";

export type Tip = { title: string; rows?: [string, string][]; note?: string; img?: string };
type At = { tip: Tip; x: number; y: number };

const Ctx = createContext<(at: At | null) => void>(() => {});

/** One floating card for the whole app; marks opt in with useTip(). */
export function TooltipLayer({ children }: { children: ReactNode }) {
  // keep the last tip after hiding so the card can fade out with its content
  const [{ at, shown }, setState] = useState<{ at: At | null; shown: At | null }>({ at: null, shown: null });
  const setAt = useCallback((next: At | null) => setState((s) => ({ at: next, shown: next ?? s.shown })), []);
  const ref = useRef<HTMLDivElement>(null);

  useLayoutEffect(() => {
    const el = ref.current;
    if (!el || !at) return;
    const w = el.offsetWidth;
    const h = el.offsetHeight;
    let left = at.x + 14;
    let top = at.y + 16;
    if (left + w > innerWidth - 8) left = at.x - 14 - w;
    if (left < 8) left = 8;
    if (top + h > innerHeight - 8) top = Math.max(8, at.y - 14 - h);
    el.style.left = `${left}px`;
    el.style.top = `${top}px`;
  }, [at]);

  useEffect(() => {
    const hide = () => setAt(null);
    addEventListener("scroll", hide, { passive: true, capture: true });
    return () => removeEventListener("scroll", hide, { capture: true });
  }, [setAt]);

  return (
    <Ctx.Provider value={setAt}>
      {children}
      <div ref={ref} role="tooltip" className={at ? "tip on" : "tip"} aria-hidden={!at}>
        {shown && <TipBody tip={shown.tip} />}
      </div>
    </Ctx.Provider>
  );
}

function TipBody({ tip }: { tip: Tip }) {
  return (
    <>
      {tip.img && <img src={tip.img} alt="" />}
      <b>{tip.title}</b>
      {tip.rows?.map(([k, v]) => (
        <div className="l" key={k}>
          <span>{k}</span>
          <span>{v}</span>
        </div>
      ))}
      {tip.note && <div className="nt">{tip.note}</div>}
    </>
  );
}

/** Props that show `tip` on hover and on keyboard focus. */
export function useTip() {
  const set = useContext(Ctx);
  return useCallback(
    (tip: Tip) => ({
      tabIndex: 0,
      onPointerMove: (e: PointerEvent) => set({ tip, x: e.clientX, y: e.clientY }),
      onPointerLeave: () => set(null),
      onFocus: (e: FocusEvent<Element>) => {
        if (!e.currentTarget.matches(":focus-visible")) return;
        const r = e.currentTarget.getBoundingClientRect();
        set({ tip, x: r.left + r.width / 2, y: r.bottom });
      },
      onBlur: () => set(null),
    }),
    [set],
  );
}
