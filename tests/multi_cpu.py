"""End-to-end CPU multigraph regression on small, deterministic native shards."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from cpu_equivalence import native


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT / "examples"))
from io_utils import HEADER
from make_demo import write_vecs


def fixture(root):
    rng = np.random.default_rng(20261121)
    paths, vectors = [], []
    for i, size in enumerate((1, 193, 67, 243, 89)):
        path = root / f"{i}.native"
        x = rng.integers(-20, 21, (size, 13)).astype("<f4")
        native(path, x, relabel=(i == 2), upper=(i == 3))
        vectors.append(x[::-1] if i == 2 else x)
        paths.append(path)
    return paths, np.concatenate(vectors)


def run(*args, success=True):
    p = subprocess.run(args, text=True, capture_output=True,
                       env={**os.environ, "PARLAY_NUM_THREADS": "1"})
    if (p.returncode == 0) != success:
        raise AssertionError((args, p.stdout, p.stderr))
    return p.stdout


def check(root, merge, query, inspect):
    inputs, base = fixture(root)
    out = root / "merged.native"
    stats = json.loads(run(merge, out, *inputs))
    params = ("threads", "batch_width", "expansion_budget", "refinement_passes")
    assert tuple(stats[k] for k in params) == (1, 5, 16, 2)
    assert stats["nodes"] == len(base) and stats["shards"] == len(inputs)
    assert len(stats["refinement_seconds"]) == 2
    raw = out.read_bytes()
    _, _, n, stride, _, _, level, entry, *_ = HEADER.unpack_from(raw)
    assert n == len(base) and level > 0
    rows = np.frombuffer(raw, dtype=np.uint8, count=n * stride, offset=HEADER.size).reshape(n, stride)
    assert np.array_equal(rows[:, 260:-8].copy().view("<f4"), base)
    assert np.array_equal(rows[:, -8:].copy().view("<u8").ravel(), np.arange(n))
    # Frozen from the research executable batch-5-16-2+upper. Integer coordinates
    # keep its squared distances exact, including on the scalar dimension fallback.
    frozen = "457e6f42e89e64ebc5d18c177df1f1e60b7fcc11561e6ca9a7e9cb02ce3e6fc5"
    assert hashlib.sha256(rows[:, :260].tobytes()).hexdigest() == frozen
    graph = json.loads(run(inspect, out, str(entry)))
    assert graph["duplicate_arcs"] == graph["self_arcs"] == 0
    assert graph["maximum_degree"] <= 64 and graph["reachable_from_entry"] == n
    stats = json.loads(run(merge, "--threads", "3", out, *inputs))
    assert stats["threads"] == 3 and out.read_bytes() == raw

    q = base[::27].copy()
    truth = np.array([np.argsort(((base - v) ** 2).sum(1), kind="stable")[:10] for v in q], dtype="<i4")
    write_vecs(root / "queries.fvecs", q)
    write_vecs(root / "truth.ivecs", truth)
    line = run(query, out, root, str(n)).strip().split(",")
    assert line[:4] == ["Q", str(n), str(len(q)), str(10 * len(q))]
    run(query, out, root, "--entry", str(entry), "16", success=False)

    # Reusing a layered output as an input invokes the strict native validator.
    chained = root / "chained.native"
    assert json.loads(run(merge, chained, out, inputs[0]))["nodes"] == n + 1
    # Two identical singleton inputs exhaust the frontier before the budget.
    run(merge, chained, inputs[0], inputs[0])
    small = json.loads(run(inspect, chained, "0"))
    assert small["nodes"] == small["reachable_from_entry"] == small["edges"] == 2
    assert small["duplicate_arcs"] == small["self_arcs"] == 0

    different_dim = root / "different.native"
    native(different_dim, base[:17, :7].copy())
    run(merge, out, inputs[0], different_dim, success=False)
    run(merge, out, inputs[0], success=False)
    run(merge, "--threads", "0", out, *inputs, success=False)
    assert out.read_bytes() == raw
    before = inputs[0].read_bytes()
    alias = root / "alias.native"
    alias.symlink_to(inputs[0])
    run(merge, alias, *inputs, success=False)
    assert inputs[0].read_bytes() == before


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="ggm_multi_") as directory:
        check(Path(directory), *map(Path, sys.argv[1:]))
