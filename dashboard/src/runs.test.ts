import { describe, expect, it } from "vitest";
import { runLabels } from "./runs";
import { RUNS } from "./test/fixtures";

describe("runLabels", () => {
  it("adds only the settings that differ from most runs", () => {
    expect([...runLabels(RUNS).values()]).toEqual([
      "pipeline · 640 px",
      "pipeline",
      "pipeline · prompt v3",
      "pipeline + recheck r1",
    ]);
  });
});
