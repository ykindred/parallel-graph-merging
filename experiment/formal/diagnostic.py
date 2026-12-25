"""Attach measured stage intervals and counters to the process that produced them."""

import json
import math


def stage_rows(case, record, directory, instrumented, snapshots):
    details = record["details"]
    gpu = case.platform == "GPU"
    dual = case.method in ("PGIM-dual CPU", "PGIM-dual GPU") and case.graph in (
        "CAGRA",
        "HNSW Layer-0",
    )
    multi = case.method == "PGIM-multi"
    fields = details.get("pgim", details) if gpu and dual else details
    times = {}
    counts = {}
    extra = {}
    rounds = []
    if dual:
        connectivity = fields.get("connectivity_seconds", 0)
        times = dict(
            Seed=fields["stage1_seconds"],
            Propagate=fields["stage2_seconds"],
            Refine=fields["stage3_seconds"] - (0 if gpu else connectivity),
            Connectivity=connectivity,
        )
        counts["Seed"] = (
            fields["gemm_pairs"]
            + fields.get("seed_search_distances", 0)
            + (fields.get("seed_fallback_pairs", 0) if gpu else 0)
        )
        if fields.get("seed_method", "projection") == "projection" and not gpu:
            n = fields["n_first"] + fields["n_second"]
            leaf = fields["leaf"]
            extra["Seed"] = {
                "projection_count": n * ((math.ceil(n / leaf) - 1).bit_length()) * fields["trees"]
            }
        if gpu and fields.get("round_distances"):
            counts["Propagate"] = sum(fields["round_distances"])
        if not gpu:
            counts["Propagate"] = fields["propagation_distances"]
        if not gpu:
            extra.setdefault("Seed", {}).update(eligible_pairs=counts["Seed"], padding=0)
        if not gpu:
            counts["Refine"] = fields["forward_distances"] + fields["reverse_distances"]
        extra.setdefault("Refine", {})["nominations"] = fields.get("nominations")
        rounds.append(
            dict(
                stage="Seed",
                seconds=times["Seed"],
                scores=counts["Seed"],
                empty=fields.get("seed_empty_rows"),
                fallback_rows=fields.get("seed_fallback_rows"),
                fallback_pairs=fields.get("seed_fallback_pairs"),
            )
        )
    elif multi and fields.get("formal_config") == "pgim-multi-share-18x3-fp32":
        times = dict(Assembly=fields["assembly_seconds"], Partition=fields["partition_seconds"],
                     Seed=fields["seed_seconds"], Requests=fields["native_route_seconds"],
                     Scoring=fields["native_join_seconds"], History=fields["propagate_join_seconds"],
                     Forward=fields["forward_seconds"], Reverse=fields["reverse_seconds"],
                     Connectivity=fields["connectivity_seconds"])
        counts["Scoring"] = fields["native_lanes"]
        extra["Scoring"] = dict(eligible_pairs=fields["native_pairs"], padding=fields["native_lanes"]-fields["native_pairs"])
        rounds = [dict(stage="Seed", seconds=times["Seed"], empty=fields["seedless"], fallback_rows=fields["seedless"]),
                  dict(stage="Propagate-1", seconds=sum(times[k] for k in ("Requests","Scoring","History")),
                       candidates=fields["witness_requests"])]
    for i, r in enumerate(fields.get("propagation_rounds", [])):
        rounds.append(
            dict(
                stage=f"Propagate-{i+1}",
                seconds=r.get("seconds"),
                scores=r["distances"],
                retained=r["new_active"],
                active_rows=r.get("published_rows"),
                candidates=r.get("proposals"),
            )
        )
    if gpu and dual:
        for i, ms in enumerate(fields.get("round_span_ms", [])):
            rounds.append(
                dict(
                    stage=f"Propagate-{i+1}",
                    seconds=ms / 1000,
                    scores=(
                        fields["round_distances"][i]
                        if i < len(fields.get("round_distances", []))
                        else None
                    ),
                    retained=(
                        fields["round_retained"][i]
                        if i < len(fields.get("round_retained", []))
                        else None
                    ),
                )
            )
    rows = {
        k: dict(stage=k, seconds=v, scores=counts.get(k), **extra.get(k, {}))
        for k, v in times.items()
    }
    if snapshots:
        return [], []  # Snapshot I/O affects the diagnostic timer.
    if not instrumented:
        return list(rows.values()), rounds
    stages = directory / "stage-events.tsv"
    if not stages.is_file():
        raise ValueError("missing stage events; use a diagnostics build and matching PiPNN library")
    overlap = 0
    union = 0
    union_events = 0
    samples = directory / "build.samples.json"
    samples = json.loads(samples.read_text()) if gpu and samples.exists() else []
    for line in stages.read_text().splitlines():
        k, *values = line.split("\t")
        if k == "#union_ns":
            union += int(values[0]) / 1e9
            union_events += 1
            continue
        start, end, wall, worker, rss_in, rss_out, peak, nsamples, calls, scored = map(int, values)
        if end < start or peak < max(rss_in, rss_out):
            raise ValueError("invalid stage boundaries: " + k)
        r = rows.setdefault(k, dict(stage=k))
        r.update(
            seconds=wall / 1e9,
            worker_seconds=worker / 1e9,
            first_ns=start,
            last_ns=end,
            start_rss_kib=rss_in,
            end_rss_kib=rss_out,
            peak_rss_kib=peak,
            samples=nsamples,
            calls=calls,
        )
        if not gpu and case.method in ("RNSM", "RNSM+MOS", "PiPNN"):
            r["scores"] = scored
        vr = [v for t, _, v in samples if start <= t <= end and v is not None]
        if vr:
            r["peak_device_bytes"] = max(vr)
        overlap += wall / 1e9
    if not union_events:
        raise ValueError("stage log lacks active-time union; rebuild matching diagnostic binaries")
    shared_seconds = max(0, overlap - union)
    required = {
        "RNSM": {
            "Self Search",
            "Reverse Neighbor",
            "Pivot Selection",
            "Cross Search",
            "Graph Update",
        },
        "RNSM+MOS": {"MOS Planning", "Candidate Discovery", "Graph Update"},
        "PiPNN": {"Partition", "Final Prune"},
    }
    if not required.get(case.method, set()) <= set(rows):
        raise ValueError("incomplete diagnostic stage coverage")
    # A leaf or a follower group may be empty on a small graph.
    if case.method == "RNSM+MOS" and (directory / "planner.log").exists():
        ext = sum(
            json.loads((directory / (k + ".log")).read_text().splitlines()[-1])[field]
            for k, field in (("centroids", "centroid_seconds"), ("planner", "planning_seconds"))
        )
        rows["MOS Planning"]["seconds"] += ext
        union += ext
    rows["Other"] = dict(stage="Other", seconds=max(0, record["core_seconds"] - union))
    for row in rows.values():
        row["overlap_seconds"] = shared_seconds
        row["counter_definition"] = (
            "executed scores; phase wall is the union of its workers; RSS sampling 10 ms plus boundaries"
        )
    return list(rows.values()), rounds
