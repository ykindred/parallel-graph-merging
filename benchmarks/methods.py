"""Per-method adapters. Every query consumes the same flat representation."""
import csv
import json
import struct

from io_utils import matrix, sha


def read_line(log, prefix):
    rows = [line for line in log.read_text().splitlines() if line.startswith(prefix+" ")]
    if len(rows) != 1:
        raise ValueError(f"{log} lacks unique {prefix} record")
    return rows[0].split()[1:]


def shared_inputs(c, needed):
    if needed & {"fgim", "hnsw-merger", "incremental"}:
        c.commands.run("adapt-sources", [c.exe("graphs"), "sources", c.data/"base.fvecs",
                       c.sources/"source0.native", c.sources/"source1.native", c.work/"graphs"])
    if "fgim" in needed:
        dest = c.work/"fgim-input"
        dest.mkdir()
        (dest/"base.fvecs").symlink_to(c.data/"base.fvecs")
        for name in ("queries.fvecs", "truth.ivecs"):
            (dest/name).symlink_to(c.panel/name)
        stride = (c.meta[0]["d"]+1)*4
        with (c.data/"base.fvecs").open("rb") as stream:
            for i, size in enumerate(c.sizes):
                left = size*stride
                with (dest/f"shard{i}.fvecs").open("wb") as f:
                    while left:
                        block = stream.read(min(left, 4 << 20))
                        if not block:
                            raise EOFError("truncated base")
                        f.write(block)
                        left -= len(block)
    if "pipnn" in needed:
        if c.pipnn is None or not c.pipnn.is_file():
            raise ValueError("PiPNN requires --pipnn-builder; see baselines/pipnn/README.md")
        x = matrix(c.data/"base.fvecs")
        with (c.work/"base.fbin").open("wb") as f:
            f.write(struct.pack("<II", *x.shape))
            for i in range(0, len(x), 4096):
                f.write(x[i:i+4096].tobytes())


def build(c, method, name, folder, options, profile=False):
    out = folder/"graph.native"
    env = {"OMP_NUM_THREADS": str(c.threads), "OMP_DYNAMIC": "false",
           "PARLAY_NUM_THREADS": str(c.threads), "OPENBLAS_NUM_THREADS": "1"}
    result = dict(method=method)
    def launch(tag, args, more=None):
        return c.commands.run(name+"-"+tag, args, {**env, **(more or {})}, c.build_cpus)
    if method == "paper":
        flags = [str(y) for k,v in options.items() for y in ("--"+k, v)]
        argv = [c.exe("merge"), c.sources/"source0.native", c.sources/"source1.native", out, "--threads", c.threads, *flags]
        log, elapsed = launch("build", argv)
        result.update(json.loads(log.read_text().splitlines()[-1]), process_seconds=elapsed)
        if profile:
            profiled = folder/"profile.native"
            log, _ = launch("memory", [*argv[:3], profiled, *argv[4:]], {"LD_PRELOAD":str(c.bin/"libggm_cuda_memory.so")})
            fields = list(map(int, read_line(log,"MEMORY_TRACE")))
            if sha(profiled) != sha(out) or fields[1] or not fields[2]:
                raise RuntimeError("GPU allocation profile failed equality/free checks")
            result["cuda_runtime_peak_allocated_bytes"] = fields[0]
            result["cuda_allocation_trace"] = fields
            profiled.unlink()
    elif method.startswith("rnsm-"):
        if c.sizes[0] > c.sizes[1] or c.sizes[0] < 3 or c.sizes[1] < 40:
            raise ValueError("RNSM reference requires small-first, ns>=3, nt>=40")
        mode = {"rnsm-gpu":"gpu-online", "rnsm-cpu":"online"}[method]
        log, elapsed = launch("build", [c.exe("rnsm"), c.data, c.sources, out, mode, c.threads],
                              {"RN_WARM":"1","RN_GPU_HASH":"1"})
        a = list(map(float,read_line(log,"RESULT")))
        result.update(read_seconds=a[0],core_seconds=a[1],write_seconds=a[2],peak_rss_kib=int(a[4]),
                      output_edges=int(a[5]),process_seconds=elapsed)
        if mode=="gpu-online":
            result["gpu_search_distances"]={k:int(read_line(log,k)[1]) for k in ("GPU_SELF","GPU_PIVOT","GPU_FOLLOWER")}
            result["explicit_device_peak_bytes"]=int(read_line(log,"GPU_BYTES")[0])
    elif method == "pipnn":
        graph = folder/"pip.graph"
        log, elapsed = launch("build", [c.pipnn, c.work/"base.fbin",graph,"-alpha","1.15"])
        terms = dict(v.split("=") for v in read_line(log,"OFFICIAL_COST"))
        cv, wall = launch("convert",[c.exe("pip_convert"),c.work/"base.fbin",graph,out,c.entry])
        a = list(map(float,read_line(cv,"CONVERT")))
        result.update(core_seconds=float(terms["build_seconds"]), read_seconds=float(terms["load_seconds"]),
                      reference_save_seconds=float(terms["save_seconds"]), common_materialize_seconds=a[0],
                      write_seconds=a[1], peak_rss_kib=max(int(terms["process_hwm_kib"]),int(a[2])),
                      output_edges=int(a[3]), process_seconds=elapsed+wall)
    else:
        native = folder/"reference"
        if method == "full-rebuild":
            log, elapsed = launch("build",[c.exe("sources"),"rebuild",c.data,native,c.source_seed])
            with (native/"build_cost.csv").open() as f:
                row = next(csv.DictReader(f))
            result.update(core_seconds=float(row["build_seconds"]),build_distances=int(row["build_ndc"]),
                          reference_save_seconds=float(row["serialize_seconds"]),peak_rss_kib=int(read_line(log,"SOURCE_RSS_KIB")[0]))
            graph = native/"rebuild.cgraph"
        else:
            if method=="incremental" and c.sizes[0]>c.sizes[1]:
                raise ValueError("incremental reference expects smaller shard first")
            if method=="fgim":
                argv = [c.exe("fgim"),c.work/"fgim-input",c.work/"graphs",native]
            elif method=="hnsw-merger":
                argv = [c.exe("hnsw_merger"),"merge",c.data,c.work/"graphs",native,4]
            elif method=="incremental":
                argv = [c.exe("incremental"),c.data,c.work/"graphs",native]
            else:
                raise ValueError(method)
            log, elapsed = launch("build",argv)
            cost = json.loads((native/"cost.json").read_text())
            result.update(core_seconds=cost["merge_seconds"],read_seconds=cost["load_seconds"],
                          reference_save_seconds=cost["serialize_seconds"],build_distances=cost["merge_ndc"],
                          peak_rss_kib=cost["process_hwm_kib"])
            if method=="fgim":
                result["reference_stages"]={}
                for line in log.read_text().splitlines():
                    if line.startswith("EXP02_STAGE "):
                        fields=dict(x.split("=") for x in line.split()[1:])
                        result["reference_stages"][fields["name"]]=dict(seconds=float(fields["seconds"]),distances=int(fields["distance_count"]))
            graph = native/"merged.cgraph"
        cv, wall = launch("flatten",[c.exe("graphs"),"flatten",c.data/"base.fvecs",graph,out,c.entry])
        timing = list(map(float,read_line(cv,"OUTPUT")))
        adapt=list(map(float,read_line(cv,"ADAPT")))
        result.update(common_adapter_process_seconds=wall,common_read_seconds=adapt[0],common_materialize_seconds=adapt[1],write_seconds=timing[7],
                      output_edges=int(read_line(cv,"EDGES")[0]),process_seconds=elapsed+wall)
    result.update(sha256=sha(out), index_bytes=out.stat().st_size)
    return result
