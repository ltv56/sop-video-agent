import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";
import { clipDetail, COMPARE, NO_ZONES, RUNS, VERDICTS, ZONES } from "./test/fixtures";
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

type Reply = unknown | { status: number; body: unknown } | ((url: URL) => unknown);

/** Stubs fetch: answers by path, so /api/runs and /api/compare can differ. */
function serve(routes: Record<string, Reply>) {
  const calls: string[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (req: Request) => {
      const url = new URL(req.url);
      calls.push(url.pathname + url.search);
      const route = routes[url.pathname];
      const r = typeof route === "function" ? route(url) : route;
      const { status, body } =
        r && typeof r === "object" && "status" in r ? (r as { status: number; body: unknown }) : { status: 200, body: r };
      return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
    }),
  );
  return calls;
}

afterEach(() => {
  vi.unstubAllGlobals();
  history.replaceState(null, "", "/");
});

describe("App", () => {
  it("lists the runs by name and mean F1", async () => {
    serve({ "/api/runs": RUNS });
    show();
    const list = within(await screen.findByRole("list", { name: "Runs" }));
    expect(list.getByText("pipeline · 640 px")).toBeInTheDocument();
    expect(list.getByText("pipeline + recheck r1")).toBeInTheDocument();
    const r1 = list.getByText("pipeline + recheck r1").closest("li")!;
    expect(r1).toHaveTextContent(".42");
    expect(screen.getByText("Runs · 4")).toBeInTheDocument();
  });

  it("shows a run's numbers in a tooltip on hover", async () => {
    serve({ "/api/runs": RUNS });
    show();
    fireEvent.pointerMove(within(await screen.findByRole("list", { name: "Runs" })).getByText("pipeline + recheck r1"));
    const tip = screen.getByRole("tooltip");
    expect(tip).toHaveTextContent("eaa24f550cb5");
    expect(tip).toHaveTextContent("false alarms0.66");
    expect(tip).toHaveTextContent("F1 per rule.35 .19");
    expect(tip).toHaveTextContent("latency p5030.4 s, 4 in parallel");
  });

  it("says so when the API cannot be reached", async () => {
    serve({ "/api/runs": { status: 500, body: { detail: "boom" } } });
    show();
    expect(await screen.findByText(/Could not load runs/)).toBeInTheDocument();
  });

  it("compares the runs picked as A and B, and keeps them in the URL", async () => {
    const calls = serve({ "/api/runs": RUNS, "/api/compare": COMPARE, "/api/verdicts": VERDICTS });
    show();
    fireEvent.change(await screen.findByLabelText("Run A"), { target: { value: "ac4903320342" } });
    fireEvent.change(screen.getByLabelText("Run B"), { target: { value: "eaa24f550cb5" } });
    expect(await screen.findByText(/resampling 134 recordings/)).toBeInTheDocument();
    expect(calls).toContain("/api/compare?a=ac4903320342&b=eaa24f550cb5");
    expect(location.search).toBe("?a=ac4903320342&b=eaa24f550cb5");
  });

  it("starts from the runs in the URL and swaps them", async () => {
    history.replaceState(null, "", "/?a=ac4903320342&b=eaa24f550cb5");
    const calls = serve({ "/api/runs": RUNS, "/api/compare": COMPARE, "/api/verdicts": VERDICTS });
    show();
    expect(await screen.findByLabelText("Run A")).toHaveValue("ac4903320342");
    fireEvent.click(screen.getByRole("button", { name: "Swap A and B" }));
    expect(screen.getByLabelText("Run A")).toHaveValue("eaa24f550cb5");
    expect(location.search).toBe("?a=eaa24f550cb5&b=ac4903320342");
    await screen.findByText(/resampling/);
    expect(calls).toContain("/api/compare?a=eaa24f550cb5&b=ac4903320342");
  });

  it("explains why runs cannot be compared", async () => {
    history.replaceState(null, "", "/?a=ac4903320342&b=eaa24f550cb5");
    serve({
      "/api/runs": RUNS,
      "/api/compare": { status: 409, body: { detail: "paired comparison needs two runs over the same clips" } },
    });
    show();
    const main = await screen.findByRole("main");
    expect(await within(main).findByText(/needs two runs over the same clips/)).toBeInTheDocument();
  });

  it("lists every metric's A, B and B − A with its CI in a table", async () => {
    history.replaceState(null, "", "/?a=ac4903320342&b=eaa24f550cb5");
    serve({ "/api/runs": RUNS, "/api/compare": COMPARE, "/api/verdicts": VERDICTS });
    show();
    fireEvent.click(await screen.findByRole("button", { name: "Table" }));
    const table = screen.getByRole("table");
    expect(within(table).getAllByRole("row")).toHaveLength(COMPARE.metrics.length + 1);
    const recall = within(table).getByRole("row", { name: /R1 recall/ });
    expect(recall).toHaveTextContent("R1 recall1.000.76−0.24−0.42 to −0.09");
    expect(within(table).getByRole("columnheader", { name: "B · pipeline + recheck r1" })).toBeInTheDocument();
  });

  it("plots F1, false alarms and clear changes; the rest stays in the table", async () => {
    history.replaceState(null, "", "/?a=ac4903320342&b=eaa24f550cb5");
    serve({ "/api/runs": RUNS, "/api/compare": COMPARE, "/api/verdicts": VERDICTS });
    show();
    const chart = await screen.findByRole("list", { name: "B − A per metric" });
    const names = within(chart)
      .getAllByRole("listitem")
      .map((r) => r.querySelector(".fm")?.textContent);
    expect(names).toEqual(["R1 recall", "R1 F1", "R2 F1", "false-alarm rate"]);
    expect(screen.getByText("1 metric with no clear difference is only in the table.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Chart" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.queryByRole("table")).toBeNull();
  });

  it("shows a metric's A, B and CI in a tooltip", async () => {
    history.replaceState(null, "", "/?a=ac4903320342&b=eaa24f550cb5");
    serve({ "/api/runs": RUNS, "/api/compare": COMPARE, "/api/verdicts": VERDICTS });
    show();
    const chart = await screen.findByRole("list", { name: "B − A per metric" });
    fireEvent.pointerMove(within(chart).getByText("R1 recall"));
    const tip = screen.getByRole("tooltip");
    expect(tip).toHaveTextContent("A · pipeline1.00");
    expect(tip).toHaveTextContent("95% CI−0.42 to −0.09");
    expect(tip).toHaveTextContent("worse: the CI is below 0");
  });

  it("marks runs A and B in the sidebar", async () => {
    history.replaceState(null, "", "/?a=ac4903320342&b=eaa24f550cb5");
    serve({ "/api/runs": RUNS, "/api/compare": COMPARE, "/api/verdicts": VERDICTS });
    show();
    const list = within(await screen.findByRole("list", { name: "Runs" }));
    expect(list.getByText("pipeline + recheck r1").closest("li")).toHaveAccessibleName(/^B /);
    expect(list.getByText("pipeline").closest("li")).toHaveAccessibleName(/^A /);
    expect(list.getByText("pipeline · 640 px").closest("li")).not.toHaveAccessibleName(/^[AB] /);
  });

  it("lists the changed verdicts, broken ones first, and filters them", async () => {
    history.replaceState(null, "", "/?a=ac4903320342&b=eaa24f550cb5");
    serve({ "/api/runs": RUNS, "/api/compare": COMPARE, "/api/verdicts": VERDICTS });
    show();
    const list = await screen.findByRole("list", { name: "Changed verdicts" });
    const ids = () =>
      within(screen.getByRole("list", { name: "Changed verdicts" }))
        .getAllByRole("listitem")
        .map((r) => r.querySelector(".cid")?.textContent);
    expect(within(list).getAllByRole("listitem")).toHaveLength(3);
    expect(ids()).toEqual(["0_tr55", "2_tr112", "4_tr9"]);
    fireEvent.click(screen.getByRole("button", { name: /Fixed/ }));
    expect(ids()).toEqual(["2_tr112", "4_tr9"]);
    fireEvent.click(screen.getByRole("button", { name: /Broke/ }));
    expect(ids()).toEqual(["0_tr55"]);
    expect(screen.getByRole("button", { name: /Broke/ })).toHaveTextContent("Broke1");
  });

  it("drops a thumbnail that cannot load instead of showing a broken image", async () => {
    history.replaceState(null, "", "/?a=ac4903320342&b=eaa24f550cb5");
    serve({ "/api/runs": RUNS, "/api/compare": COMPARE, "/api/verdicts": VERDICTS });
    show();
    const list = await screen.findByRole("list", { name: "Changed verdicts" });
    fireEvent.error(list.querySelector("img")!);
    expect(list.querySelectorAll("img")).toHaveLength(2);
    expect(list.querySelectorAll(".th")).toHaveLength(3);
  });

  it("shows what the truth, A and B said in a verdict's tooltip", async () => {
    history.replaceState(null, "", "/?a=ac4903320342&b=eaa24f550cb5");
    serve({ "/api/runs": RUNS, "/api/compare": COMPARE, "/api/verdicts": VERDICTS });
    show();
    const list = await screen.findByRole("list", { name: "Changed verdicts" });
    fireEvent.pointerMove(within(list).getByText("0_tr55"));
    const tip = screen.getByRole("tooltip");
    expect(tip).toHaveTextContent("0_tr55 · R1");
    expect(tip).toHaveTextContent("truthviolation");
    expect(tip).toHaveTextContent("A · pipelineflagged");
    expect(tip).toHaveTextContent("B · pipeline + recheck r1not flagged");
    expect(tip).toHaveTextContent("B broke it");
    expect(tip.querySelector("img")).toHaveAttribute("src", "/api/frame?clip=0_tr55&t=3&w=320");
  });

  it("shows the first frame as a thumbnail on each changed verdict", async () => {
    history.replaceState(null, "", "/?a=ac4903320342&b=eaa24f550cb5");
    serve({ "/api/runs": RUNS, "/api/compare": COMPARE, "/api/verdicts": VERDICTS });
    show();
    const list = await screen.findByRole("list", { name: "Changed verdicts" });
    const thumbs = [...list.querySelectorAll("img")];
    expect(thumbs.map((t) => t.getAttribute("src"))).toEqual([
      "/api/frame?clip=0_tr55&t=0&w=96",
      "/api/frame?clip=2_tr112&t=0&w=96",
      "/api/frame?clip=4_tr9&t=0&w=96",
    ]);
  });

  it("lays the changed verdicts out by class and rule in the Grid view", async () => {
    history.replaceState(null, "", "/?a=ac4903320342&b=eaa24f550cb5");
    serve({ "/api/runs": RUNS, "/api/compare": COMPARE, "/api/verdicts": VERDICTS });
    show();
    await screen.findByRole("list", { name: "Changed verdicts" });
    fireEvent.click(screen.getByRole("button", { name: "Grid" }));
    const grid = screen.getByRole("table", { name: "Changed verdicts by class and rule" });
    expect(within(grid).getAllByRole("columnheader").map((h) => h.textContent)).toEqual(["", "R1", "R3"]);
    expect(within(grid).getAllByRole("rowheader").map((h) => h.textContent)).toEqual([
      "Safe Walkway Violation",
      "Safe Walkway",
      "Closed Panel Cover",
    ]);
    const row = within(grid).getByRole("row", { name: /Safe Walkway Violation/ });
    expect(within(row).getByLabelText("0_tr55, broke")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Fixed/ }));
    expect(within(grid).queryByLabelText("0_tr55, broke")).toBeNull();
  });

  it("filters the verdicts by the metric row clicked in the chart", async () => {
    history.replaceState(null, "", "/?a=ac4903320342&b=eaa24f550cb5");
    serve({ "/api/runs": RUNS, "/api/compare": COMPARE, "/api/verdicts": VERDICTS });
    show();
    const chart = await screen.findByRole("list", { name: "B − A per metric" });
    await screen.findByRole("list", { name: "Changed verdicts" });
    const ids = () =>
      within(screen.getByRole("list", { name: "Changed verdicts" }))
        .getAllByRole("listitem")
        .map((r) => r.querySelector(".cid")?.textContent);
    const recall = within(chart).getByRole("button", { name: /R1 recall/ });
    fireEvent.click(recall);
    expect(recall).toHaveAttribute("aria-pressed", "true");
    expect(ids()).toEqual(["0_tr55", "2_tr112"]);
    fireEvent.click(within(chart).getByRole("button", { name: /false-alarm rate/ }));
    expect(ids()).toEqual(["2_tr112", "4_tr9"]);
    fireEvent.click(screen.getByRole("button", { name: "Show all rules" }));
    expect(ids()).toEqual(["0_tr55", "2_tr112", "4_tr9"]);
  });

  describe("clip drawer", () => {
    const routes = {
      "/api/runs": RUNS,
      "/api/compare": COMPARE,
      "/api/verdicts": VERDICTS,
      "/api/clip": (url: URL) => clipDetail(url.searchParams.get("clip")!),
      "/api/zones": (url: URL) => (url.searchParams.get("clip") === "0_tr55" ? ZONES : NO_ZONES),
    };
    const open = async () => {
      history.replaceState(null, "", "/?a=ac4903320342&b=eaa24f550cb5");
      serve(routes);
      show();
      const list = await screen.findByRole("list", { name: "Changed verdicts" });
      fireEvent.click(within(list).getByText("0_tr55"));
      return screen.findByRole("region", { name: "Clip 0_tr55" });
    };

    it("opens a clicked verdict's clip beside the list and hides the runs sidebar", async () => {
      const drawer = await open();
      expect(location.search).toContain("clip=0_tr55");
      expect(await within(drawer).findByText("Safe Walkway Violation · 6.0 s")).toBeInTheDocument();
      expect(await within(drawer).findByText("A on 0_tr55")).toBeInTheDocument();
      expect(within(drawer).getByText("B on 0_tr55")).toBeInTheDocument();
      expect(screen.queryByRole("list", { name: "Runs" })).toBeNull();
      const row = within(screen.getByRole("list", { name: "Changed verdicts" })).getByText("0_tr55").closest("li");
      expect(row).toHaveAttribute("aria-current", "true");
    });

    it("shows six frames from the clip", async () => {
      const drawer = await open();
      await within(drawer).findByText("A on 0_tr55");
      const frames = within(drawer).getAllByRole("img");
      expect(frames).toHaveLength(6);
      expect(frames[0]).toHaveAttribute("src", "/api/frame?clip=0_tr55&t=0.5&w=320");
    });

    it("moves between clips with the buttons and arrow keys, and closes on Esc", async () => {
      await open();
      expect(screen.getByRole("button", { name: "Previous clip" })).toBeDisabled();
      fireEvent.click(screen.getByRole("button", { name: "Next clip" }));
      expect(await screen.findByRole("region", { name: "Clip 2_tr112" })).toBeInTheDocument();
      fireEvent.keyDown(document.body, { key: "ArrowDown" });
      expect(await screen.findByRole("region", { name: "Clip 4_tr9" })).toBeInTheDocument();
      expect(screen.getByRole("button", { name: "Next clip" })).toBeDisabled();
      fireEvent.keyDown(document.body, { key: "ArrowUp" });
      expect(await screen.findByRole("region", { name: "Clip 2_tr112" })).toBeInTheDocument();
      fireEvent.keyDown(screen.getByRole("button", { name: "Next clip" }), { key: "Escape" });
      expect(screen.queryByRole("region", { name: /^Clip/ })).toBeNull();
      expect(location.search).not.toContain("clip=");
      expect(screen.getByRole("list", { name: "Runs" })).toBeInTheDocument();
    });

    it("shows the zone and the feet over the frame in the 2D tab, at the chosen time", async () => {
      const drawer = await open();
      fireEvent.click(await within(drawer).findByRole("tab", { name: "2D zone" }));
      const view = await within(drawer).findByRole("img", { name: "Frame with the R1 zone and people's feet" });
      expect(view.querySelector("polygon")).toBeInTheDocument();
      const feet = () => [...view.querySelectorAll("circle")].map((c) => c.getAttribute("class"));
      expect(feet()).toEqual(["foot in", "foot in"]);
      const slider = within(drawer).getByRole("slider", { name: "Time" });
      expect(slider).toHaveAttribute("step", "0.5");
      fireEvent.change(slider, { target: { value: "1" } });
      expect(feet()).toEqual(["foot out"]);
      expect(drawer.querySelector("image")).toHaveAttribute("href", "/api/frame?clip=0_tr55&t=1&w=960");
    });

    it("explains why a clip has no 2D tab", async () => {
      const drawer = await open();
      fireEvent.click(within(screen.getByRole("list", { name: "Changed verdicts" })).getByText("2_tr112"));
      const tab = await within(await screen.findByRole("region", { name: "Clip 2_tr112" })).findByRole("tab", {
        name: "2D zone",
      });
      expect(tab).toHaveAttribute("aria-disabled", "true");
      fireEvent.pointerMove(tab);
      expect(screen.getByRole("tooltip")).toHaveTextContent("No zones run has this clip");
      expect(drawer).toBeInTheDocument();
    });

    it("opens a clip from the keyboard", async () => {
      history.replaceState(null, "", "/?a=ac4903320342&b=eaa24f550cb5");
      serve(routes);
      show();
      const list = await screen.findByRole("list", { name: "Changed verdicts" });
      fireEvent.keyDown(within(list).getByText("4_tr9").closest("li")!, { key: "Enter" });
      expect(await screen.findByRole("region", { name: "Clip 4_tr9" })).toBeInTheDocument();
    });
  });
});
