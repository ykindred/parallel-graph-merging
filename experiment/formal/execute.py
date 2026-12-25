"""Prepare shared graph inputs, bind benchmark processes, and retain each build's evidence."""

import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import numpy as np
from .commands import KINDS, schedule
from .data import digest, fresh, source, vecs, write_json
from .protocol import check_panel
from .plan import ROOT, CPU_BUDGETS, GPU_BUDGETS
from .results import score
from .memory import CoreMemory, interval_peak

spec = importlib.util.spec_from_file_location(
    "pgim_cpu_binding", ROOT / "benchmarks/cpu_fairness/launch.py"
)
binding = importlib.util.module_from_spec(spec)
spec.loader.exec_module(binding)


from functools import lru_cache

@lru_cache(maxsize=512)
def checked_payload(path, dev, inode, size, mtime, ctime):
    return digest(path)

def verify(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    for name, expected in manifest["sha256"].items():
        payload=(directory / name).resolve(strict=True)
        st=payload.stat()
        if checked_payload(payload,st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns) != expected:
            raise ValueError(f"input hash mismatch at {directory/name}")
    return manifest


def launch(argv, output, workers, profile, smoke, gpu=False, observe=False):
    cores, topo = binding.select(workers, None, gpu_host=gpu)
    if not smoke and not gpu and "AMD EPYC 9654" not in Path("/proc/cpuinfo").read_text():
        raise ValueError("formal CPU work requires the configured EPYC 9654")
    env = binding.profile_env(profile, cores)
    if gpu:
        cards = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"], text=True
        )
        selected = env.get("CUDA_VISIBLE_DEVICES", "0")
        if "," in selected:
            raise ValueError("expected exactly one visible GPU")
        gpu_ids = [r.split(", ", 2) for r in cards.strip().splitlines()]
        matches = [r for r in gpu_ids if selected in r[:2]]
        if not matches or (not smoke and "A800" not in matches[0][2]):
            raise ValueError("incorrect GPU model or selection")
        uuid = matches[0][1]
        gpu_name = matches[0][2]
    else:
        uuid = gpu_name = None

    def bind():
        os.sched_setaffinity(0, cores)

    t0 = time.monotonic()
    samples = []
    nvpeak = None
    started = time.time()
    boundaries = {}
    cpu_memory = not gpu and output.stem in (
        "build",
        "input-adapter",
        "output-adapter",
        "planner",
        "centroids",
    )
    cpu_intervals = output.with_suffix(".core-memory.tsv")
    if cpu_memory:
        env["GGM_CPU_MEMORY_FILE"] = str(cpu_intervals)
    else:
        env.pop("GGM_CPU_MEMORY_FILE", None)
    watch = gpu and output.name == "build.log"
    prefix = output.with_suffix(".memory")
    if watch:
        env["GGM_MEMORY_BOUNDARY"] = str(prefix)
    if gpu:
        try:
            import pynvml as nv

            nv.nvmlInit()
            handle = nv.nvmlDeviceGetHandleByUUID(uuid)
        except Exception as exc:
            if not smoke:
                raise RuntimeError(
                    "PID-scoped NVML unavailable for formal GPU measurement"
                ) from exc
            nv = None
    else:
        nv = None
    executable = Path(shutil.which(str(argv[0])) or argv[0])
    with output.open("x") as log:
        p = subprocess.Popen(
            list(map(str, argv)), stdout=log, stderr=subprocess.STDOUT, env=env, preexec_fn=bind
        )
        try:
            while True:
                pid, exit_status, usage = os.wait4(p.pid, os.WNOHANG)
                if pid:
                    break
                rss_kib = None
                vram = None
                if observe or gpu or cpu_memory:
                    try:
                        for line in Path(f"/proc/{p.pid}/status").read_text().splitlines():
                            if line.startswith("VmRSS:"):
                                rss_kib = int(line.split()[1])
                                break
                    except FileNotFoundError:
                        pass
                    if nv:
                        values = [
                            v.usedGpuMemory
                            for v in nv.nvmlDeviceGetComputeRunningProcesses(handle)
                            if v.pid == p.pid
                        ]
                        if values and values[0] is not None and 0 < values[0] < (1 << 60):
                            vram = int(values[0])
                            nvpeak = max(nvpeak or 0, vram)
                    stamp = time.monotonic_ns()
                    samples.append([stamp, rss_kib, vram])
                    if watch:
                        for phase in ("input", "end"):
                            mark = Path(str(prefix) + "." + phase)
                            if phase not in boundaries and mark.is_file():
                                boundaries[phase] = (stamp, vram, rss_kib)
                                Path(str(mark) + ".ack").touch(exist_ok=False)
                time.sleep(0.01 if observe or gpu or cpu_memory else 0.04)
        except BaseException:
            p.kill()
            p.wait()
            raise
        code = os.waitstatus_to_exitcode(exit_status)
        p.returncode = code
    if nv:
        nv.nvmlShutdown()
    meta = dict(
        argv=list(map(str, argv)),
        pid=p.pid,
        exit=code,
        wall_s=time.monotonic() - t0,
        rss_kib=usage.ru_maxrss,
        started=started,
        finished=time.time(),
        cpu_s=usage.ru_utime + usage.ru_stime,
        cores=cores,
        topology=[r for r in topo if r["cpu"] in cores],
        executable_sha256=digest(executable),
        profile=profile,
        gpu=gpu_name,
        gpu_uuid=uuid,
        device_bytes=nvpeak,
        affinity={k: env.get(k) for k in binding.KEYS},
        sample_period_ms=10 if gpu or observe or cpu_memory else None,
    )
    if cpu_memory and code == 0:
        meta["core_rss_kib"], meta["core_samples"] = interval_peak(cpu_intervals, samples)
    if watch and code == 0:
        if set(boundaries) != {"input", "end"}:
            raise RuntimeError("missing GPU build memory boundaries")
        lo, hi = boundaries["input"][0], boundaries["end"][0]
        core = [s for s in samples if lo <= s[0] <= hi]
        meta["core_samples"] = len(core)
        meta["resident_bytes"] = boundaries["input"][1]
        meta["core_device_bytes"] = max((s[2] for s in core if s[2] is not None), default=None)
        meta["core_rss_kib"] = max((s[1] for s in core if s[1] is not None), default=None)
        if not smoke and (meta["resident_bytes"] is None or meta["core_device_bytes"] is None):
            raise RuntimeError("incomplete PID-scoped NVML core interval")
    if samples:
        write_json(output.with_suffix(".samples.json"), samples)
    write_json(output.with_suffix(".process.json"), meta)
    if code:
        raise RuntimeError(f"{argv[0]} exited {code}, see {output}")
    if gpu and not smoke and nvpeak is None:
        raise RuntimeError("NVML yielded no device memory measurement for build/query PID")
    return meta


def check_source_files(c, kind, manifest):
    if kind in ("l0", "full"):
        names = {f"source{i}.native" for i in range(c.shards)}
    elif kind == "cagra":
        names = {"source0.u32", "source1.cagra", "source0.cagra", "source1.u32"}
    else:
        names = {"a/graph", "b/graph"}
    missing = names - manifest["sha256"].keys()
    if missing:
        raise ValueError("incomplete shared input graph set: " + ", ".join(sorted(missing)))


def fgim_vectors(layout, manifest):
    """Prepare the contiguous vector files needed only by the author's FGIM loader."""
    dest = layout / "fgim-vectors"
    if dest.exists():
        if verify(dest)["layout"] != digest(layout / "manifest.json"):
            raise ValueError("FGIM vectors belong to a different layout")
        return
    with fresh(dest) as output:
        for name in ("base.fvecs", "queries.fvecs", "truth.ivecs", "sizes.txt"):
            (output / name).hardlink_to(layout / name)
        vectors = source(layout / "base.fbin")
        offset = 0
        for i, n in enumerate(manifest["sizes"]):
            with (output / f"shard{i}.fvecs").open("xb") as f:
                for j in range(offset, offset + n, 8192):
                    vecs(f, vectors[j : min(j + 8192, offset + n)])
            offset += n
        write_json(
            output / "manifest.json",
            dict(
                layout=digest(layout / "manifest.json"),
                sha256={f.name: digest(f) for f in output.iterdir()},
            ),
        )


def large_first_trace(lines, prefix, sizes):
    order = sorted(range(len(sizes)), key=lambda i: -sizes[i])
    previous = order[0]
    weight = sizes[previous]
    expected = []
    for i, shard in enumerate(order[1:]):
        expected.append([previous, shard, weight, sizes[shard]])
        previous = len(sizes) + i
        weight += sizes[shard]
    actual = [list(map(int, line.split()[1:5])) for line in lines if line.startswith(prefix+" ")]
    if actual != expected:
        raise ValueError("large-first operator trace disagrees with the input shard sizes")
    return actual


def prepare_sources(paths, c, threads, nsg_builder=None):
    p = paths.layout(c)
    canonical = paths.canonical(c)
    check_panel(json.loads((canonical / "manifest.json").read_text()), c.dataset)
    m = verify(p)
    kind = KINDS[c.graph]
    if m["canonical"] != digest(canonical / "manifest.json"):
        raise ValueError("layout belongs to another canonical input")
    if c.method == "FGIM":
        fgim_vectors(p, m)
    target = paths.sources(c)
    if target.exists():
        v = verify(target)
        check_source_files(c, kind, v)
        if v["layout"] != digest(p / "manifest.json"):
            raise ValueError("source belongs to another layout")
        return
    with fresh(target) as out:
        log = []

        def run(*cmd):
            file = out / f"prep-{len(log)}.log"
            record = launch(cmd, file, threads, "parlay", m["smoke"], kind == "cagra")
            log.append(record)

        if kind in ("l0", "full"):
            start = 0
            for i, n in enumerate(m["sizes"]):
                raw = out / f"raw-{i}.native"
                run(
                    paths.cpu / "ggm_layer0_rebuild",
                    p / "base.fbin",
                    start,
                    n,
                    11 + i,
                    threads,
                    raw,
                    *([p / "levels.u8"] if kind == "full" else []),
                )
                run(
                    paths.cpu / "ggm_level0",
                    raw,
                    out / f"source{i}.native",
                    *(["--keep-levels"] if kind == "full" else []),
                )
                raw.unlink()
                start += n
        elif kind == "cagra":
            run(
                paths.gpu / "ggm_cagra",
                "--action",
                "prepare",
                "--base",
                canonical / "base.fvecs",
                "--mapping",
                p / "original.u32",
                "--n",
                m["n"],
                "--cut",
                m["sizes"][0],
                "--cache",
                out,
                "--output",
                out / "prepared.jsonl",
                "--export-source-rows",
                1,
            )
        else:
            command = [
                sys.executable,
                ROOT / "benchmarks/flat_sources.py",
                kind,
                p / "base.fvecs",
                out,
                "--threads",
                threads,
                "--degree",
                32 if kind == "nsg" else 64,
                "--parts",
                "a",
                "b",
            ]
            if kind == "nsg":
                if not nsg_builder:
                    raise ValueError("set --nsg-builder to the pinned NSG executable")
                command += ["--nsg-builder", nsg_builder]
            run(*command)
        files = [
            f
            for f in out.rglob("*")
            if f.is_file() and (f.name.startswith("source") or f.name == "graph")
        ]
        if not files:
            raise RuntimeError("no input graphs produced")
        settings = {
            "l0": {
                "M": 32,
                "efConstruction": 200,
                "layer_mode": "flat",
                "seeds": [11 + i for i in range(c.shards)],
            },
            "full": {
                "M": 32,
                "efConstruction": 200,
                "layer_mode": "canonical fixed",
                "level_sha256": m["sha256"]["levels.u8"],
                "seeds": [11 + i for i in range(c.shards)],
            },
            "cagra": {
                "graph_degree": 64,
                "intermediate_degree": 128,
                "source_solver": "NN_DESCENT",
            },
            "nsg": {"R": 32, "K": 100, "L": 100, "C": 500},
            "vamana": {"R": 64, "L": 200, "alpha": 1.2},
        }
        manifest = dict(
            layout=digest(p / "manifest.json"),
            kind=kind,
            settings=settings[kind],
            generator_commit=subprocess.check_output(
                ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
            ).strip(),
            sha256={str(f.relative_to(out)): digest(f) for f in files},
            commands=log,
            smoke=m["smoke"],
        )
        check_source_files(c, kind, manifest)
        write_json(out / "manifest.json", manifest)


def centroids(directory, out):
    m = json.loads((directory / "manifest.json").read_text())
    x = source(directory / "base.fbin")
    centers = []
    lo = 0
    memory = CoreMemory()
    begin = time.monotonic()
    for n in m["sizes"]:
        acc = np.zeros(m["dim"], dtype="d")
        for l in range(lo, lo + n, 8192):
            acc += x[l : min(l + 8192, lo + n)].sum(axis=0, dtype="d")
        centers.append(acc / n)
        lo += n
    sec = time.monotonic() - begin
    memory.finish()
    with out.open("xb") as f:
        vecs(f, np.asarray(centers, dtype="<f4"))
    print(json.dumps({"centroid_seconds": sec}))


def numbers(lines, key):
    for line in lines:
        if line.startswith(key + " "):
            return line.split()[1:]
    raise ValueError("missing measurement " + key)


def evaluate(c, p, run, jobs, meta, info, build_only=False):
    def lines(stage):
        return (run / (stage + ".log")).read_text().splitlines()

    def objs(seq):
        return [json.loads(v) for v in seq if v.startswith("{")]

    m = c.method
    kind = KINDS[c.graph]
    build = lines("build")
    record = {}
    layers = []
    if kind == "cagra":
        details = objs((run / "build.jsonl").read_text().splitlines())
        r = next(a for a in details if "core_seconds" in a)
        core = r["core_seconds"]
        output = run / "index.cagra"
        adj = np.memmap(run / "edges.u32", "<u4", mode="r")
        if len(adj) != info["n"] * 64:
            raise ValueError("invalid CAGRA output size")
        r["edges"] = len(adj)
        r["maximum_degree"] = 64
        r["nodes"] = info["n"]
        topology = dict(r)
        top = next((a for a in details if a.get("type") == "topology"), {})
        topology["reachable_from_entry"] = top.get("reachable_from_zero", r.get("reachable_from_0"))
        if topology["reachable_from_entry"] is None:
            raise ValueError("missing measured GPU reachability")
        if m == "PGIM-dual GPU" and topology["reachable_from_entry"] != info["n"]:
            raise ValueError("unreachable CAGRA PGIM output")
    else:
        output = run / ("index.graph" if kind in ("nsg", "vamana") else "index.native")
        topology = objs(lines("inspect"))[-1]
        if topology.get("nodes", topology.get("n")) != info["n"] or topology.get(
            "maximum_degree", topology.get("max_degree", 0)
        ) > (32 if kind == "nsg" else 64):
            raise ValueError("invalid output graph size or degree")
        if sum(
            topology.get(k, 0)
            for k in ("duplicate_arcs", "self_arcs", "duplicate_edges", "self_edges")
        ):
            raise ValueError("self or duplicate output neighbors")
        if m in ("PGIM-dual CPU", "PGIM-multi") and kind == "l0":
            r = objs(build)[-1]
            core = r["core_seconds"]
        elif m == "PGIM-dual CPU" and kind in ("nsg", "vamana"):
            r = objs(build)[-1]
            core = r["merge_s"]
        elif m == "PiPNN" or (kind in ("full", "nsg", "vamana") and m != "Incremental Insertion" and not (m == "HNSW-Merger" and kind == "full")):
            r = {}
            core = float(numbers(build, "NATIVE_CORE")[0])
            if m == "HNSW-Merger":
                r["kernel_seconds"] = float(numbers(build, "HM_NATIVE_KERNEL")[0])
            for l in build:
                if l.startswith("LAYER "):
                    _, i, n, s = l.split()
                    layers.append(dict(level=int(i), nodes=int(n), seconds=float(s)))
        elif m == "HNSW Rebuild":
            r = {}
            core = float(numbers(build, "HNSW_CORE")[0])
        elif m == "Incremental Insertion":
            r = {}
            core = float(numbers(build, "INSERT_CORE")[0])
        elif m in ("HNSW-Merger", "HNSW-Merger-large-first", "HNSW-Merger+MOS") and "input-adapter" not in meta:
            r = objs(build)[-1]
            mode = {"HNSW-Merger": ("full" if kind == "full" else "dual"), "HNSW-Merger-large-first": "large-first",
                    "HNSW-Merger+MOS": "mos"}[m]
            if (r["method"] != "HNSW-Merger" or r["mode"] != mode or r["global_distance_counter"]
                    or r["nodes"] != info["n"] or r["entry"] != info["full_entry" if kind == "full" else "entry"]):
                raise ValueError("HNSW-Merger output or counting mode differs from the formal configuration")
            core = r["core_seconds"]
            if mode == "large-first":
                r["steps"] = large_first_trace(build, "HNSW_STEP", info["sizes"])
            if mode == "mos":
                r["edges_order"] = [list(map(int, row.split()[1:])) for row in build if row.startswith("EDGE ")]
                if len(r["edges_order"]) != r["operations"]:
                    raise ValueError("incomplete HNSW-Merger MOS operation log")
                if (run / "planner.log").exists():
                    external = (objs(lines("planner"))[-1]["planning_seconds"]
                                + objs(lines("centroids"))[-1]["centroid_seconds"])
                    if r["external_planning_reported"]:
                        raise ValueError("HNSW-Merger MOS planning cost recorded twice")
                    core += external
                    r["external_planning_seconds"] = external
                    r["external_planning_reported"] = True
                    r["core_seconds"] = core
        elif m == "FGIM":
            # Existing reference-format runs retain their original timer and provenance.
            r = json.loads((run / "reference/cost.json").read_text())
            core = r["merge_seconds"]  # native input construction, Combine, unique legal rows
            r["public_input_conversion_seconds"] = float(numbers(lines("input-adapter"), "SOURCE_ADAPT")[0])
            r["public_output_conversion_seconds"] = float(numbers(lines("output-adapter"), "ADAPT")[1])
        elif m == "RNSM":
            r = {}
            core = float(numbers(build, "RESULT")[1])
        elif m in ("PGIM-dual+Huffman", "PGIM-dual+Large-first"):
            r = {}
            v = numbers(build, "PAIRWISE")
            core = float(v[0])
            r.update(operations=int(v[1]), intermediate_rows=int(v[2]))
            if m == "PGIM-dual+Large-first":
                r["steps"] = large_first_trace(build, "LF_STEP", info["sizes"])
        elif m in ("RNSM+MOS", "PGIM-dual+MOS"):
            r = {}
            v = numbers(build, "MOS")
            core = float(v[0])
            r["operations"] = int(v[1])
            edges = [list(map(int, s.split()[1:])) for s in build if s.startswith("EDGE ")]
            graph = [set() for _ in range(c.shards)]
            for a, b in edges:
                graph[a].add(b)
                graph[b].add(a)
            diameter = 0
            for i in range(c.shards):
                dist = {i: 0}
                todo = [i]
                for u in todo:
                    for v in graph[u] - dist.keys():
                        dist[v] = dist[u] + 1
                        todo.append(v)
                if len(dist) != c.shards:
                    raise ValueError("disconnected MOS plan")
                diameter = max(diameter, max(dist.values()))
            plan = float(numbers(build, "PLANNING")[1])
            if (run / "planner.log").exists():
                external = (
                    objs(lines("planner"))[-1]["planning_seconds"]
                    + objs(lines("centroids"))[-1]["centroid_seconds"]
                )
                plan += external
                core += external
            r.update(
                planning_seconds=plan,
                edges_order=edges,
                diameter=diameter,
                maximum_partition_degree=max(map(len, graph)),
            )
        else:
            raise ValueError(m)
    if kind == "full":
        assignment = (p.canonical(c) if c.task == "Rebuild" else p.layout(c)) / "levels.u8"
        levels = np.memmap(assignment, "u1", mode="r")
        membership = digest(assignment)
        checked = {
            int(x[1]): (int(x[2]), int(x[3]))
            for x in (line.split() for line in lines("inspect"))
            if x and x[0] == "LAYER_CHECK"
        }
        if not layers:
            if not checked:raise ValueError("native multilayer validation emitted no rows")
            layers=[dict(level=level,nodes=count) for level,(count,_) in sorted(checked.items())]
        for layer in layers:
            level = layer["level"]
            n, width = checked[level]
            if (
                n != layer["nodes"]
                or n != np.count_nonzero(levels >= level)
                or width > (32 if level else 64)
            ):
                raise ValueError("invalid native hierarchy membership or degree")
            layer.update(max_degree=width, membership_sha256=membership)
            if c.task != "Rebuild":
                a = int(np.count_nonzero(levels[: info["sizes"][0]] >= level))
                layer.update(a=a, b=n - a)
    if core <= 0:
        raise ValueError("missing core timer")
    if m.startswith("PGIM") and c.variant != "No Connectivity Repair" and kind != "cagra":
        if topology.get("reachable_from_entry", topology.get("reachable")) != info["n"]:
            raise ValueError("PGIM output unreachable from the specified entry")
    build_meta = meta["build"]
    costs = [
        meta[j.stage]["rss_kib"]
        for j in jobs
        if j.stage in ("build", "input-adapter", "output-adapter", "planner", "centroids")
    ]
    record.update(
        core_seconds=core,
        details=r,
        topology=[topology],
        layers=layers,
        output_sha256=digest(output),
        peak_rss_kib=max(costs),
        peak_device_bytes=build_meta.get("core_device_bytes"),
        core_rss_kib=max(
            (v["core_rss_kib"] for v in meta.values() if v.get("core_rss_kib") is not None),
            default=None,
        ),
        resident_bytes=build_meta.get("resident_bytes"),
    )
    if build_only:
        return record
    rows = read_queries(run, kind)
    record.update(
        queries=rows, targets=score(rows, GPU_BUDGETS if kind == "cagra" else CPU_BUDGETS)
    )
    return record


def read_queries(run, kind):
    rows = []

    def lines(stage):
        return (run / (stage + ".log")).read_text().splitlines()

    def objs(seq):
        return [json.loads(v) for v in seq if v.startswith("{")]

    if kind == "cagra":
        for q in objs((run / "queries.jsonl").read_text().splitlines()):
            if q.get("type") == "query":
                rows.append(
                    dict(
                        sweep=q["split"],
                        budget=q["itopk"],
                        queries=q["queries"],
                        seconds=q["seconds"],
                        id_hits=q["id_hits"],
                        hits=q["hits"],
                    )
                )
    else:
        for sweep in ("Q1", "Q2", "Q3"):
            block = lines(sweep)
            for extra in sorted(run.glob(f"{sweep}-extra-*.log")):
                block.extend(extra.read_text().splitlines())
            for line in block:
                if line.startswith("Q,"):
                    _, b, n, h, sec, signature, strict = line.split(",")
                    rows.append(
                        dict(
                            sweep=sweep,
                            budget=int(b),
                            queries=int(n),
                            hits=int(h),
                            seconds=float(sec),
                            id_hits=int(strict),
                            signature=signature,
                        )
                    )
                elif line.startswith("{"):
                    q = json.loads(line)
                    rows.append(
                        dict(
                            sweep=sweep,
                            **{
                                k: q[k] for k in ("budget", "queries", "hits", "seconds", "id_hits")
                            },
                        )
                    )
    return rows
