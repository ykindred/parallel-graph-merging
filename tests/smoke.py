"""Exercise the production commands on deterministic synthetic data."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment"))
from formal.commands import Paths
from formal.data import layout, prepare
from formal.execute import prepare_sources
from formal.plan import load_plan
from formal.run import run_case

GROUPS = {
    "cpu": "dual-2 hnsw rnsm-2 pipnn fgim-2 merger-2 multi-8 multi-50 fgim-8 "
           "merger-large-8 merger-mos-8 rnsm-mos-8 dual-mos-8 dual-large-8 huffman-8",
    "full": "dual-full-2 rnsm-full-2 merger-full-2 insert-full-2 pipnn-full",
    "flat": "dual-nsg-2 rnsm-nsg-2 merger-nsg-2 pipnn-nsg "
            "dual-vamana-2 rnsm-vamana-2 merger-vamana-2 pipnn-vamana",
    "gpu": "dual-cagra-2 fastener-cagra-2",
    "gpu-diagnostic": "dual-cagra-2",
    "diagnostic": "dual-2 pipnn rnsm-2 rnsm-mos-8",
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--build", type=Path, default=Path("build"))
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--cases", nargs="+")
    p.add_argument("--group", choices=[*GROUPS, "variants"], default="cpu")
    p.add_argument("--repeat", type=int, default=1)
    args = p.parse_args()
    build = args.build.resolve()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    cases = load_plan()
    ids = args.cases
    if not ids and args.group == "variants":
        ids = [k for k, c in cases.items() if c.dataset == "DEEP10M" and c.variant != "Full / Default"]
    if not ids:
        ids = ["deep10m-" + k for k in GROUPS[args.group].split()]
    diagnostic = "stages" if args.group.endswith("diagnostic") else None
    if diagnostic:
        build = build / "diagnostic"
    paths = Paths(root, build / "cpu", build / "gpu")
    os.environ["GGM_PIPNN_LIBRARY"] = str(build / "pip/libggm_pipnn.so")
    x, q = root / "synthetic.npy", root / "reserved.npy"
    if not x.exists():
        rng = np.random.default_rng(20261126)
        np.save(x, rng.normal(size=(4096, 96)).astype("f"))
        np.save(q, rng.normal(size=(257, 96)).astype("f"))
    errors = []
    for name in ids:
        c = cases[name]
        if c.dataset != "DEEP10M":
            p.error("the synthetic test uses DEEP10M commands")
        try:
            if not paths.canonical(c).exists():
                prepare(paths.canonical(c), c, x, q, args.threads, True, 4096, 257)
            if c.task != "Rebuild":
                if not paths.layout(c).exists():
                    layout(paths.layout(c), paths.canonical(c), c)
                prep = Paths(root, args.build.resolve() / "cpu", args.build.resolve() / "gpu")
                prepare_sources(prep, c, args.threads, prep.cpu / "nsg_build")
            file = run_case(paths, c, args.repeat, args.threads, diagnostic)
            rec = json.loads(file.read_text())
            assert rec["smoke"] and rec["status"] == "Success"
            if c.platform == "CPU":
                assert rec["core_rss_kib"] > 0 and rec["peak_rss_kib"] > 0
                for stage in ("build", "input-adapter", "output-adapter", "centroids", "planner"):
                    if stage in rec["processes"]:
                        assert rec["processes"][stage]["core_samples"] >= 2, stage
            print("PASS", name, len(rec["queries"]), flush=True)
        except Exception as exc:
            errors.append((name, repr(exc)))
            print("FAIL", name, repr(exc), flush=True)
    if errors:
        raise SystemExit(f"{len(errors)} failure(s)")


if __name__ == "__main__":
    main()
