from pathlib import Path

import pytest
from pydantic import ValidationError

from sop_video_agent.rules import Rule, load_rules

CONFIG = Path(__file__).parent.parent / "config" / "rules.yaml"


def test_repo_rules_load() -> None:
    rules = load_rules(CONFIG)
    assert [r.id for r in rules] == ["R1", "R2", "R3", "R4"]
    assert all(r.question for r in rules)


def test_duplicate_ids_rejected(tmp_path: Path) -> None:
    path = tmp_path / "rules.yaml"
    path.write_text(
        "rules:\n"
        "  - {id: R1, title: a, question: q, labels: [x]}\n"
        "  - {id: R1, title: b, question: q, labels: [y]}\n"
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_rules(path)


def test_rule_requires_question() -> None:
    with pytest.raises(ValidationError):
        Rule(id="R9", title="t", labels=["x"])  # type: ignore[call-arg]


def test_hints_are_optional_and_loaded(tmp_path: Path) -> None:
    path = tmp_path / "rules.yaml"
    path.write_text(
        "rules:\n"
        "  - {id: R1, title: a, question: q, labels: [x], hint: look at the floor}\n"
        "  - {id: R2, title: b, question: q, labels: [y]}\n"
    )
    r1, r2 = load_rules(path)
    assert r1.hint == "look at the floor"
    assert r2.hint == ""
