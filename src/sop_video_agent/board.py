"""Read-only API behind the dashboard: the runs listed in results/benchmark.yaml."""

from pathlib import Path

from fastapi import APIRouter
from pydantic import BaseModel

from sop_video_agent.eval import false_alarm_rate, rule_metrics
from sop_video_agent.pipeline import RunResult, load_run
from sop_video_agent.report import score, summarize_usage
from sop_video_agent.results import SPLIT_ROLE, load_benchmark, method
from sop_video_agent.truth import TruthTable, load_truth


class RuleF1(BaseModel):
    rule: str
    f1: float


class RunSummary(BaseModel):
    run_id: str
    method: str
    model: str
    prompt_version: str
    max_side: int
    split: str
    units: int
    unit: str
    f1: list[RuleF1]
    mean_f1: float
    false_alarms: float
    latency_p50_s: float
    workers: int


class Board:
    """Runs and labels, read once from a results folder."""

    def __init__(self, results: Path) -> None:
        self.configure(results)

    def configure(self, results: Path) -> None:
        self.results = results
        self._runs: dict[str, RunResult] | None = None
        self._truth: TruthTable | None = None

    def runs(self) -> dict[str, RunResult]:
        if self._runs is None:
            path = self.results / "benchmark.yaml"
            if not path.exists():
                self._runs = {}
                return self._runs
            bench = load_benchmark(path)
            self._runs = {rid: load_run(self.results / f"{rid}.json") for rid in bench.runs}
            if bench.labels:
                self._truth = load_truth(self.results / bench.labels)
        return self._runs

    def truth(self) -> TruthTable | None:
        self.runs()
        return self._truth


def summarize(run: RunResult, truth: TruthTable | None) -> RunSummary:
    cfg = run.config
    scoring = score(run, truth)
    preds = scoring.predictions
    f1 = [RuleF1(rule=r, f1=rule_metrics(preds, r).f1) for r in sorted({p.rule_id for p in preds})]
    return RunSummary(
        run_id=run.run_id,
        method=method(cfg).replace("`", ""),
        model=cfg.model,
        prompt_version=cfg.prompt_version,
        max_side=cfg.max_side,
        split=SPLIT_ROLE.get(cfg.split, cfg.split),
        units=scoring.count,
        unit=scoring.unit,
        f1=f1,
        mean_f1=sum(r.f1 for r in f1) / len(f1) if f1 else 0.0,
        false_alarms=false_alarm_rate(preds),
        latency_p50_s=summarize_usage(run).p50_s,
        workers=cfg.workers,
    )


board = Board(Path("results"))
router = APIRouter(prefix="/api")


@router.get("/runs")
def list_runs() -> list[RunSummary]:
    truth = board.truth()
    return [summarize(run, truth) for run in board.runs().values()]
