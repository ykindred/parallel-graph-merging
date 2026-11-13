"""Run a frozen two-shard experiment. All paths are supplied by the caller."""
import argparse
import csv
import hashlib
import itertools
import json
import os
import platform
import random
import re
import shutil
import statistics
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

from io_utils import Commands, check_sources, header, matrix, sha, table, write_json
from methods import build, shared_inputs

ROOT = Path(__file__).resolve().parents[1]


def describe(argv):
    try:
        proc = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=ROOT)
        return proc.stdout.strip() if not proc.returncode else None
    except FileNotFoundError:
        return None


def source_digest():
    digest=hashlib.sha256()
    files=[ROOT/"CMakeLists.txt"]
    for name in ("src","include","tools","benchmarks","baselines","third_party"):
        files.extend(p for p in (ROOT/name).rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix!=".pyc")
    for p in sorted(files):
        digest.update(p.relative_to(ROOT).as_posix().encode()+b"\0"+bytes.fromhex(sha(p)))
    return digest.hexdigest()


def query_rows(log):
    rows = {}
    for line in log.read_text().splitlines():
        if line.startswith("Q,"):
            _, ef, n, hits, seconds, digest = line.split(",")
            rows[int(ef)] = (int(n), int(hits), float(seconds), int(digest))
    return rows


def measure(c, graphs, efs, repetitions, limit):
    times, work, blocks = {}, {}, []
    query_args = [c.panel,"--entry",c.entry,"--limit",limit]
    for name, index in graphs.items():
        log, _ = c.commands.run(name+"-work",[c.exe("query_work"),index,*query_args,*efs],cpu=c.query_cpu)
        rows = query_rows(log)
        sums = {ef:[0,0,0,0] for ef in efs}
        with log.open() as f:
            for line in f:
                if line.startswith("W,"):
                    _,ef,_,_,_,d,e,s=line.rstrip().split(",")
                    row=sums[int(ef)]
                    for j,value in enumerate((1,d,e,s)):
                        row[j]+=int(value)
        for ef in efs:
            n,h,_,digest=rows[ef]
            if sums[ef][0]!=n:
                raise ValueError("incomplete query counters")
            work[name,ef]=(h/n/10,digest,[v/n for v in sums[ef][1:]])
            times[name,ef]=[]
    for rep in range(repetitions):
        rng=random.Random(20261111+rep//2)
        methods=list(graphs)
        rng.shuffle(methods)
        if rep%2: methods.reverse()
        ef_order=list(efs)
        rng.shuffle(ef_order)
        if rep%2: ef_order.reverse()
        for name in methods:
            log,_=c.commands.run(f"{name}-time-{rep}",[c.exe("query"),graphs[name],*query_args,*ef_order],cpu=c.query_cpu)
            for ef,(n,h,sec,digest) in query_rows(log).items():
                recall,expected,_=work[name,ef]
                if (n,h,digest)!=(limit,round(recall*n*10),expected):
                    raise ValueError("timed and instrumented answers differ")
                times[name,ef].append(sec/n)
                blocks.append(dict(method=name,block=rep,ef=ef,queries=n,hits=h,seconds=sec,digest=str(digest)))
    table(c.out/"blocks.csv",blocks)
    curves=[]
    for name,ef in times:
        r,_,cost=work[name,ef]
        latency=statistics.median(times[name,ef])
        curves.append(dict(method=name,ef=ef,recall=r,latency_s=latency,qps=1/latency,
                           distances=cost[0],expanded=cost[1],scanned=cost[2]))
    table(c.out/"curves.csv",curves)
    return curves


def matched(curves, targets):
    # Preserve measured ef order. A local recall reversal can yield multiple brackets.
    for name,group in itertools.groupby(curves,key=lambda row:row["method"]):
        rows=sorted(group,key=lambda r:r["ef"])
        for target in targets:
            exact=[(a,a) for a in rows if a["recall"]==target]
            adjacent=[(a,b) for a,b in zip(rows,rows[1:]) if min(a["recall"],b["recall"])<target<max(a["recall"],b["recall"])]
            brackets=exact or adjacent
            for i,pair in enumerate(brackets or [None]):
                out=dict(method=name,target=target,bracket=i+1 if pair else None,ef_lo=None,ef_hi=None,qps=None,
                         latency_s=None,distances=None,expanded=None,scanned=None)
                if pair:
                    a,b=pair
                    out.update(ef_lo=a["ef"],ef_hi=b["ef"])
                    t=(target-a["recall"])/(b["recall"]-a["recall"]) if a!=b else 0
                    for key in ("latency_s","distances","expanded","scanned"):
                        out[key]=a[key]+t*(b[key]-a[key])
                    out["qps"]=1/out["latency_s"]
                yield out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--sources",type=Path)
    p.add_argument("--panel",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--bin-dir",type=Path,default=ROOT/"build")
    p.add_argument("--config",type=Path,default=ROOT/"benchmarks/paper.json")
    p.add_argument("--case",default="demo")
    p.add_argument("--methods",default="paper")
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--limit",type=int)
    p.add_argument("--threads",type=int,default=16)
    p.add_argument("--query-cpu",type=int,default=min(os.sched_getaffinity(0)))
    p.add_argument("--build-cpus")
    p.add_argument("--pipnn-builder",type=Path)
    p.add_argument("--keep-indexes",action="store_true")
    p.add_argument("--profile-memory",action="store_true")
    args=p.parse_args()
    cfg=json.loads(args.config.read_text())
    case=cfg["cases"][args.case]
    names=args.methods.split(",")
    specs={n:cfg["methods"][n] for n in names}
    if len(specs)!=len(names) or not all(re.fullmatch(r"[a-zA-Z0-9_-]+",n) for n in names):
        raise ValueError("method identifiers must be distinct and filesystem-safe")
    if args.repeats<1 or args.threads<1 or args.query_cpu not in os.sched_getaffinity(0):
        raise ValueError("invalid repetitions, thread count or CPU affinity")
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    logs=out/"logs"
    logs.mkdir()
    c=SimpleNamespace(data=args.data.resolve(),panel=(args.panel or args.data).resolve(),out=out,
                      bin=args.bin_dir.resolve(),commands=Commands(logs),threads=args.threads,
                      pipnn=args.pipnn_builder.resolve() if args.pipnn_builder else None,
                      build_cpus=args.build_cpus,query_cpu=args.query_cpu,source_seed=case["source_seed"])
    c.exe=lambda name: c.bin/("ggm_"+name)
    c.sizes=list(map(int,(c.data/"sizes.txt").read_text().split()))
    if len(c.sizes)!=2 or min(c.sizes)<1 or ("sizes" in case and c.sizes!=case["sizes"]):
        raise ValueError("shard sizes disagree with case")
    c.sources=args.sources.resolve() if args.sources else out/"sources"
    if not args.sources:
        c.commands.run("prepare",[c.exe("sources"),"build",c.data,c.sources,c.source_seed],cpu=c.build_cpus)
    c.meta=check_sources(c.data,c.sources,c.sizes)
    if "dimension" in case and case["dimension"]!=c.meta[0]["d"]:
        raise ValueError("case dimension mismatch")
    c.entry=c.meta[0]["entry"] if c.meta[0]["level"]>=c.meta[1]["level"] else c.sizes[0]+c.meta[1]["entry"]
    queries=matrix(c.panel/"queries.fvecs")
    truth=matrix(c.panel/"truth.ivecs",False)
    limit=len(queries) if args.limit is None else args.limit
    if not 0<limit<=len(queries) or len(queries)!=len(truth) or queries.shape[1]!=c.meta[0]["d"] or truth.shape[1]<10:
        raise ValueError("invalid query panel")
    hashes={f:sha(c.panel/f) for f in ("queries.fvecs","truth.ivecs")}
    base_hash=sha(c.data/"base.fvecs")
    if "base_sha" in case and (case["base_sha"]!=base_hash or case["source_sha"]!=[m["sha256"] for m in c.meta]):
        raise ValueError("input fingerprints differ from the frozen case; register a separate case for new inputs")
    info=dict(config=cfg,case=args.case,args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
              sizes=c.sizes,sources=c.meta,base_sha256=base_hash,panel_sha256=hashes,queries=limit,
              common_entry=c.entry,metric="squared L2",top_k=10,query_threads=1,query_order_seed=20261111,
              commit=describe(["git","rev-parse","HEAD"]),worktree=describe(["git","status","--short"]),host=platform.platform(),
              source_sha256=source_digest(),cpu=describe(["lscpu"]),gpu=describe(["nvidia-smi","--query-gpu=name,driver_version,memory.total","--format=csv,noheader"]),
              memory=Path("/proc/meminfo").read_text().splitlines()[0],compiler=describe(["c++","--version"]),
              binaries={f.name:sha(f) for f in c.bin.glob("ggm_*") if f.is_file() and os.access(f,os.X_OK)},
              pipnn_sha256=sha(c.pipnn) if c.pipnn else None)
    cache=c.bin/"CMakeCache.txt"
    if cache.is_file():
        keys=("CMAKE_BUILD_TYPE:","CMAKE_CUDA_COMPILER:","CMAKE_CUDA_ARCHITECTURES:","CMAKE_CXX_COMPILER:","CMAKE_CXX_FLAGS_RELEASE:","CMAKE_CUDA_FLAGS_RELEASE:")
        info["cmake"]=[line for line in cache.read_text().splitlines() if line.startswith(keys)]
        nvcc=next((line.split("=",1)[1] for line in info["cmake"] if line.startswith("CMAKE_CUDA_COMPILER:")),None)
        info["nvcc"]=describe([nvcc,"--version"]) if nvcc else None
    write_json(out/"manifest.json",info)
    with tempfile.TemporaryDirectory(dir=out,prefix="scratch-") as scratch:
        c.work=Path(scratch)
        shared_inputs(c,{v["method"] for v in specs.values()})
        graphs={}
        for name,spec in specs.items():
            dest=c.work/name
            dest.mkdir()
            cost=build(c,spec["method"],name,dest,spec.get("options",{}),args.profile_memory)
            inspect,_=c.commands.run(name+"-inspect",[c.exe("inspect"),dest/"graph.native",c.entry])
            cost["topology"]=json.loads(inspect.read_text())
            if "output_edges" in cost and cost["topology"]["edges"]!=cost["output_edges"]:
                raise ValueError("reported output edge count differs from saved graph")
            write_json(out/(name+"-build.json"),cost)
            graphs[name]=dest/"graph.native"
            if args.keep_indexes:
                graphs[name]=Path(shutil.move(str(graphs[name]),out/(name+".native")))
        curves=measure(c,graphs,case["efs"],args.repeats,limit)
        table(out/"matched.csv",list(matched(curves,cfg["targets"])))
    print(out/"matched.csv")


if __name__=="__main__":
    main()
