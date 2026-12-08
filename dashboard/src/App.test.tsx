import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";
import { RUNS } from "./test/fixtures";

function show() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(
    <QueryClientProvider client={client}>
      <App />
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

  it("says so when the API cannot be reached", async () => {
    serve({ detail: "boom" }, 500);
    show();
    expect(await screen.findByText(/Could not load runs/)).toBeInTheDocument();
  });
});
