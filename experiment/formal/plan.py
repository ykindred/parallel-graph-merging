from dataclasses import dataclass
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
THREADS = (1, 2, 4, 8, 16, 32, 64, 96)
CPU_BUDGETS = (16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024)
GPU_BUDGETS = (16, 32, 48, 64, 96, 128, 192, 256, 384, 512)
TARGETS = (0.90, 0.92, 0.95, 0.98, 0.99)
@dataclass(frozen=True)
class Case:
    id: str
    dataset: str
    method: str
    platform: str
    graph: str
    n: int
    dim: int
    shards: int
    ratio: str
    partition: str
    task: str
    variant: str
    cores: int
    seed: int
    budgets: tuple
    extensions: tuple = ()
    partner: str = ""
    order: tuple = ()

    def run_id(self, repetition):
        if repetition not in (1, 2, 3):
            raise ValueError("expected build repetition 1, 2 or 3")
        return f"{self.id}-R{repetition}"


def load_plan():
    settings = json.loads((ROOT / "configs/cases.json").read_text())
    cases = {}
    for key, row in settings.items():
        row["budgets"] = tuple(row.get("budgets", GPU_BUDGETS if row["platform"] == "GPU" else CPU_BUDGETS))
        row["extensions"] = tuple(row.get("extensions", ()))
        row["order"] = tuple(row.get("order", ()))
        cases[key] = Case(key, **row)
    return cases
