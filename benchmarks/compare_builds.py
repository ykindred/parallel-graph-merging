"""Compare two merge binaries on identical shards. Run on an otherwise idle machine."""
import argparse
import hashlib
import json
import statistics
import subprocess
import time
from pathlib import Path

COUNTERS = ("gemm_pairs", "propagation_distances", "forward_distances", "reverse_distances",
            "output_edges", "entry", "recipient_rows", "sparse", "host_fallback_rows")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compare(args):
    args.out.mkdir(parents=True, exist_ok=False)
    binaries = {"reference": args.reference.resolve(), "candidate": args.candidate.resolve()}
    sources = [p.resolve() for p in args.shards]
    manifest = {"inputs": [digest(p) for p in sources],
                "executables": {k: digest(v) for k, v in binaries.items()},
                "arguments": args.merge_args, "pairs": args.pairs}
    (args.out / "inputs.json").write_text(json.dumps(manifest, indent=2))
    expected = None
    pairs = []
    with (args.out / "measurements.jsonl").open("x") as log:
        for i in range(-1, args.pairs):
            sample = {}
            order = ("reference", "candidate") if i % 2 == 0 else ("candidate", "reference")
            for label in order:
                graph = args.out / "output.native"
                cmd = [binaries[label], *sources, graph, *args.merge_args]
                start = time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
                result = subprocess.run(cmd, text=True, capture_output=True, check=True)
                wall = time.clock_gettime(time.CLOCK_MONOTONIC_RAW) - start
                row = json.loads(result.stdout)
                identity = (digest(graph), *(row[k] for k in COUNTERS))
                if expected is None:
                    expected = identity
                if identity != expected:
                    raise RuntimeError(f"Graph or counter mismatch at pair {i}, {label}. See {graph}.")
                log.write(json.dumps(dict(block=i, implementation=label, command=list(map(str, cmd)),
                                          wall_seconds=wall, sha256=identity[0], stats=row)) + "\n")
                log.flush()
                graph.unlink()
                sample[label] = (row["core_seconds"], wall)
            if i >= 0:
                pairs.append([x / y for x, y in zip(sample["reference"], sample["candidate"])])
    report = {name: {"median_paired_speedup": statistics.median(x[i] for x in pairs),
                     "paired_speedups": [x[i] for x in pairs]}
              for i, name in enumerate(("core", "whole_process"))}
    (args.out / "comparison.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--shards", type=Path, nargs=2, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("merge_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.pairs < 3:
        parser.error("use at least three measured pairs")
    if args.merge_args[:1] == ["--"]:
        args.merge_args.pop(0)
    compare(args)
