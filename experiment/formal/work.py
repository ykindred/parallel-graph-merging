"""Report work in diagnostic builds without mixing their timers into build times."""
import json
import re

from .plan import load_plan


def diagnostic_rows(root):
    cases = load_plan()
    for file in sorted((root / "diagnostics").glob("*-stages/record.json")):
        d = json.loads(file.read_text())
        c = cases[d["case"]]
        if d["diagnostic"] != "stages" or d["status"] != "Success":
            raise ValueError(f"invalid diagnostic record {file}")
        row = dict(case=c.id, run=d["run_id"], smoke=d["smoke"], method=c.method)
        timed = root / "runs" / d["run_id"] / "record.json"
        if timed.is_file():
            t = json.loads(timed.read_text())
            for key in ("input_sha256", "canonical_sha256", "case_settings", "commit", "smoke"):
                if t[key] != d[key]:
                    raise ValueError(f"diagnostic replay differs in {key} for {file}")
            row["same_graph"] = t["output_sha256"] == d["output_sha256"]
            if c.method == "PGIM-dual CPU" and not row["same_graph"]:
                raise ValueError(f"graph mismatch for {file}")

        phases = {p["stage"]: p for p in d["phases"]}
        counts = {s: m["scores"] for s, m in phases.items() if m.get("scores") is not None}
        row.update(counts)
        row["scores"] = sum(counts.values())
        if c.method == "PGIM-dual CPU" and c.graph == "HNSW Layer-0":
            f = d["details"]
            row.update(projections=phases["Seed"].get("projection_count"),
                       fallback=f["seed_fallback_pairs"], cached=f["propagation_cache_hits"],
                       forward=f["forward_distances"], reverse=f["reverse_distances"])
            if sum(r["scores"] for r in d["rounds"][1:]) != counts["Propagate"]:
                raise ValueError("inconsistent propagation counters")
        if c.method == "PiPNN" and c.graph == "HNSW Layer-0":
            log = file.with_name("build.log").read_text()

            def number(key):
                return int(re.search(re.escape(key) + r": (\d+)", log).group(1))

            row.update(memberships=number("Total points"), buckets=number("Total buckets"))
            if number("# of comparisons during clustering") != counts["Partition"]:
                raise ValueError("inconsistent PiPNN counters")
        yield row, [dict(run=d["run_id"], **s) for s in d["phases"]]
