import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";
import { RUNS } from "./test/fixtures";
import { TooltipLayer } from "./tooltip";

function show() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(
    <QueryClientProvider client={client}>
      <TooltipLayer>
        <App />
      </TooltipLayer>
    </QueryClientProvider>,
  );
}

function serve(body: unknown, status = 200) {
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } })),
  );
}

afterEach(() => vi.unstubAllGlobals());

describe("App", () => {
  it("lists the runs by name and short id", async () => {
    serve(RUNS);
    show();
    expect(await screen.findByText("pipeline · 640 px")).toBeInTheDocument();
    expect(screen.getByText("pipeline + recheck r1")).toBeInTheDocument();
    expect(screen.getByText("eaa24f5")).toBeInTheDocument();
    expect(screen.getByText("Runs · 4")).toBeInTheDocument();
  });

  it("shows a run's numbers in a tooltip on hover", async () => {
    serve(RUNS);
    show();
    fireEvent.pointerMove(await screen.findByText("pipeline + recheck r1"));
    const tip = screen.getByRole("tooltip");
    expect(tip).toHaveTextContent("eaa24f550cb5");
    expect(tip).toHaveTextContent("false alarms0.66");
    expect(tip).toHaveTextContent("F1 per rule.35 .19");
    expect(tip).toHaveTextContent("latency p5030.4 s, 4 in parallel");
  });

  it("says so when the API cannot be reached", async () => {
    serve({ detail: "boom" }, 500);
    show();
    expect(await screen.findByText(/Could not load runs/)).toBeInTheDocument();
  });
});
