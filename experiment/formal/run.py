"""Run independent build repetitions and retain their configuration and provenance."""

import contextlib
from dataclasses import asdict
import hashlib
import json
import os
import re
import struct
from pathlib import Path
import shutil
import signal
import socket
import time
import subprocess
from .commands import schedule, KINDS
from .protocol import check_panel, cache_key
from .data import digest, write_json
from .execute import check_source_files, evaluate, launch, read_queries, verify
from .results import score
from .plan import CPU_BUDGETS, GPU_BUDGETS
from .plan import ROOT


def sha_git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def verify_measurement_checkout():
    if sha_git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("formal runs require a clean source tree")


def binary_record(file, commit, diagnostic):
    path = Path(file)
    record = json.loads(Path(str(path) + ".provenance.json").read_text())
    if (
        not record["clean"]
        or record["commit"] != commit
        or record["sha256"] != digest(path)
        or record["diagnostic"] != bool(diagnostic)
    ):
        raise ValueError("binary build record does not match checkout and run mode: " + str(path))
    return record


def run_case(paths, c, rep, smoke=0, diagnostic=None):
    if diagnostic and c.method not in (
        "PGIM-dual CPU",
        "PGIM-dual GPU",
        "PiPNN",
        "RNSM",
        "RNSM+MOS",
    ):
        raise ValueError("no planned stage diagnosis for " + c.method)
    base = paths.canonical(c)
    canonical = verify(base)
    check_panel(canonical, c.dataset)
    if canonical["dataset"] != c.dataset or (
        not smoke and (canonical["n"], canonical["dim"]) != (c.n, c.dim)
    ):
        raise ValueError("canonical panel differs from approved case")
    if bool(smoke) != canonical["smoke"]:
        raise ValueError("smoke/formal inputs must be kept separate")
    info = canonical
    input_sha = None
    reference_vectors_sha = None
    if c.task != "Rebuild":
        info = verify(paths.layout(c))
        sources = verify(paths.sources(c))
        if info["canonical"] != digest(base / "manifest.json") or sources["layout"] != digest(
            paths.layout(c) / "manifest.json"
        ):
            raise ValueError("incompatible shard graph or panel manifest")
        check_source_files(c, KINDS[c.graph], sources)
        if c.method == "FGIM":
            ref = paths.layout(c) / "fgim-vectors"
            if verify(ref)["layout"] != sources["layout"]:
                raise ValueError("FGIM vector layout mismatch")
            reference_vectors_sha = digest(ref / "manifest.json")
        input_sha = digest(paths.sources(c) / "manifest.json")
    if not smoke:
        verify_measurement_checkout()
    root = paths.result(c, rep)
    if diagnostic:
        if not diagnostic.replace("-", "").isalnum():
            raise ValueError("invalid diagnostic suffix")
        root = paths.root / "diagnostics" / (c.run_id(rep) + "-" + diagnostic)
    root.mkdir(parents=True, exist_ok=False)
    commit = sha_git("rev-parse", "HEAD")
    jobs = schedule(
        c,
        paths,
        root,
        info,
        smoke or None,
        smoke or None,
        bool(diagnostic and diagnostic.startswith("topology")), budgets=c.budgets,
    )
    rec = dict(
        run_id=c.run_id(rep),
        case=c.id,
        repeat=rep,
        smoke=bool(smoke),
        diagnostic=diagnostic,
        status="Not-run",
        commit=commit,
        started=time.time(),
        case_settings=asdict(c),
        platform=c.platform,
        effective_commands=[{"stage": j.stage, "argv": j.argv} for j in jobs],
        input_sha256=input_sha,
        fgim_vectors_sha256=reference_vectors_sha,
        canonical_sha256=digest(base / "manifest.json"),
        protocol_key=cache_key(c.dataset),
        dataset_protocol=canonical["dataset_protocol"],
        content_key=canonical["content_key"],
        host=socket.gethostname(),
    )
    if smoke and sha_git("status", "--porcelain"):
        rec["working_diff_sha256"] = hashlib.sha256(
            subprocess.check_output(["git", "-C", str(ROOT), "diff", "HEAD"])
        ).hexdigest()
    file = root / "record.json"

    def persist():
        tmp = file.with_suffix(".tmp")
        write_json(tmp, rec)
        tmp.replace(file)

    def stop(signum, frame):
        rec["status"] = "Timeout" if signum == signal.SIGUSR1 else "Invalid"
        persist()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGUSR1, stop)
    signal.signal(signal.SIGTERM, stop)
    meta = {}
    current_stage = "preflight"
    persist()
    snapshots_requested = bool(diagnostic and diagnostic.startswith("topology"))
    if diagnostic:
        os.environ["GGM_STAGE_EVENTS"] = str(root / "stage-events.tsv")
        if snapshots_requested:
            if c.method not in ("PGIM-dual CPU", "PGIM-multi") or KINDS[c.graph] != "l0":
                raise ValueError("intermediate snapshots apply to native flat PGIM outputs")
            snapshots = root / "snapshots"
            snapshots.mkdir()
            os.environ["GGM_SNAPSHOTS"] = str(snapshots)
    try:
        if not smoke:
            files = {str(j.argv[0]) for j in jobs if Path(j.argv[0]).name.startswith("ggm_")}
            if c.method == "PiPNN":
                plugin = os.environ.get("GGM_PIPNN_LIBRARY")
                if not plugin:
                    raise ValueError("set GGM_PIPNN_LIBRARY to the compiled author library")
                files.add(plugin)
            rec["build_records"] = {f: binary_record(f, commit, diagnostic) for f in sorted(files)}
        for j in jobs:
            query = j.stage.startswith("Q") or j.stage == "query"
            current_stage = "build validation" if query and "core_seconds" not in rec else j.stage
            if query and "core_seconds" not in rec:
                rec.update(evaluate(c, paths, root, jobs, meta, info, build_only=True))
                persist()
            p = (7 if c.platform == "GPU" else 64) if query else c.cores
            profile = (
                "parlay"
                if j.stage == "build" and (c.method.startswith("PGIM") or c.method == "PiPNN")
                else "openmp"
            )
            if c.platform == "GPU":
                profile = "parlay"  # CUDA libraries may start their own host pools.
            # Parlay and its native C++ pool must inherit the entire selected mask.
            current_stage = j.stage
            meta[j.stage] = launch(
                j.argv,
                root / (j.stage + ".log"),
                smoke or p,
                profile,
                bool(smoke),
                c.platform == "GPU",
                bool(diagnostic),
            )
        if "core_seconds" not in rec:
            raise ValueError("missing measured build before query")
        current_stage = "query"
        rows = read_queries(root, KINDS[c.graph])
        grid = c.budgets
        if c.method == "PGIM-multi":
            for b in grid:
                group = {(q["hits"], q["signature"]) for q in rows if q["budget"] == b}
                if len(group) != 1:
                    raise ValueError(f"inconsistent answers across sweeps for budget {b}")
            from .profile import check_config
            check_config(c, rec["details"])
            if rec["details"]["nodes"] != info["n"]:
                raise ValueError("incorrect Multi graph size")
        rec.update(queries=rows, targets=score(rows, grid))
        current_stage = "output validation"
        kind = KINDS[c.graph]
        entry = info["full_entry"] if kind == "full" else info["entry"]
        if kind in ("nsg", "vamana"):
            entry = rec["topology"][0]["entry"]
        if kind == "cagra":
            entry = 0  # Structural analysis starts at row zero.
        canonical_entry = entry
        if c.task != "Rebuild":
            with (paths.layout(c) / "original.u32").open("rb") as mapping:
                mapping.seek(entry * 4)
                (canonical_entry,) = struct.unpack("<I", mapping.read(4))
        rec.update(
            entry=entry,
            entry_canonical=canonical_entry,
            query_entry=(
                "cuVS SINGLE_CTA native initialization" if kind == "cagra" else canonical_entry
            ),
        )
        rec["processes"] = meta
        from .diagnostic import stage_rows

        rec["phases"], rec["rounds"] = stage_rows(
            c, rec, root, bool(diagnostic), snapshots_requested
        )
        builds = {j.stage: meta[j.stage]["executable_sha256"] for j in jobs if j.stage != "inspect"}
        plugin = os.environ.get("GGM_PIPNN_LIBRARY")
        if c.method == "PiPNN":
            if not plugin:
                raise ValueError("set GGM_PIPNN_LIBRARY to fingerprint the loaded author library")
            builds["pipnn_library"] = digest(plugin)
        rec["binaries"] = builds
        fingerprint = [
            commit,
            rec["canonical_sha256"],
            input_sha,
            reference_vectors_sha,
            asdict(c),
            builds,
        ]
        rec["fingerprint"] = hashlib.sha256(
            json.dumps(fingerprint, sort_keys=True).encode()
        ).hexdigest()
        rec["status"] = "Success"
    except Exception as exc:
        rec["error"] = str(exc)
        rec["failed_stage"] = current_stage
        log = (root / (j.stage + ".log")) if "j" in locals() else None
        end = log.read_text(errors="replace")[-8000:].lower() if log and log.exists() else ""
        rec["status"] = (
            "Capacity-infeasible"
            if str(exc).startswith("Capacity-infeasible:")
            else (
                "OOM"
                if any(
                    s in end
                    for s in ("out of memory", "cudaerrormemoryallocation", "std::bad_alloc")
                )
                else (
                    "Query-unavailable"
                    if current_stage in ("Q1", "Q2", "Q3", "query")
                    else "Invalid"
                )
            )
        )
        raise
    finally:
        rec["finished"] = time.time()
        rec["processes"] = meta
        persist()
        if diagnostic:
            os.environ.pop("GGM_STAGE_EVENTS", None)
            os.environ.pop("GGM_SNAPSHOTS", None)
    return file
