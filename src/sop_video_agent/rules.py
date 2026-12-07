from pathlib import Path

import yaml
from pydantic import BaseModel


class Rule(BaseModel):
    id: str
    title: str
    question: str
    labels: list[str]
    hint: str = ""


def load_rules(path: Path) -> list[Rule]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    rules = [Rule(**r) for r in raw["rules"]]
    ids = [r.id for r in rules]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate rule ids")
    return rules
