"""Exercise all bundled baseline adapters on identical vectors and a common query panel."""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"examples"))
from make_demo import generate

METHODS = ["paper", "fgim", "hnsw-merger", "rnsm-cpu", "rnsm-gpu", "incremental", "full-rebuild"]


def check(root, binaries):
    data = root/"data"
    result = root/"run"
    generate(data, 192, 576, 24, 24, 11)
    subprocess.run([sys.executable, ROOT/"benchmarks/run.py", "--data", data,
                    "--bin-dir", binaries, "--out", result, "--repeats", "1",
                    "--threads", "1", "--methods", ",".join(METHODS)], check=True)
    with (result/"curves.csv").open() as f:
        curve = list(csv.DictReader(f))
    for method in METHODS:
        cost = json.loads((result/(method+"-build.json")).read_text())
        topology = cost["topology"]
        assert topology["nodes"] == 768 and topology["maximum_degree"] <= 64
        assert cost["core_seconds"] > 0 and cost["index_bytes"] > 0
        points = [r for r in curve if r["method"] == method]
        assert len(points) == 7
        assert all(0 <= float(r["recall"]) <= 1 and float(r["expanded"]) > 0 for r in points)
    assert not list(result.glob("scratch-*"))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temporary:
        check(Path(temporary), Path(sys.argv[1]))
