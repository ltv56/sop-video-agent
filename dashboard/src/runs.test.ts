import { describe, expect, it } from "vitest";
import { runLabels, signed } from "./runs";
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

describe("signed", () => {
  it("puts a sign on non-zero values and none on values that round to zero", () => {
    expect(signed(0.052)).toBe("+0.05");
    expect(signed(-0.24)).toBe("−0.24");
    expect(signed(-0.003)).toBe("0.00");
    expect(signed(0)).toBe("0.00");
  });
});
