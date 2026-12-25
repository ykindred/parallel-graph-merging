import json
import os
from .data import digest
from .execute import launch


def read(path):
    return json.loads(path.read_text())


def stage_profile(paths,c,info,run,record,scratch,bin_dir,threads, *, full_topology=None):
    out=run/"diagnostic";out.mkdir()
    snapshot=bool(full_topology)
    flags=[] if c.variant=="Full / Default" else ["--ablate", c.variant]
    graph=scratch/"diagnostic.native"; markers=out/"marks.tsv"
    if snapshot:os.environ["GGM_RELEASE_SNAPSHOTS"]=str(scratch)
    os.environ["GGM_AUDIT_PROFILE"]=str(markers)
    shards=[paths.sources(c)/f"source{i}.native" for i in range(c.shards)]
    try:
        proc=launch([bin_dir/"ggm_profile_pgim_multi","--threads",threads,"--entry",info["entry"],*flags,graph,*shards],
                    out/"build.log",threads,"parlay",record["smoke"])
    finally:
        os.environ.pop("GGM_RELEASE_SNAPSHOTS",None);os.environ.pop("GGM_AUDIT_PROFILE",None)
    if digest(graph)!=record["output_sha256"]:raise ValueError("diagnostic graph differs from timed graph")
    graph.unlink()
    marks={}
    for line in markers.read_text().splitlines():
        f=line.split("\t")
        if f[0]=="M":marks[f[1]]=(round(float(f[2])*1e9),int(f[3]),int(f[5])+int(f[6]))
    samples=read(out/"build.samples.json")
    spans={"Assembly":("resident_inputs","assembly"),"Partition":("assembly","partition"),
           "Seed":("partition","seed"),"Requests":("seed","requests"),"Scoring":("requests","scored"),
           "History":("scored","history"),"Forward":("history","after_forward"),
           "Reverse":("after_forward","after_publish"),"Connectivity":("after_publish","final")}
    measures={}
    for stage,(a,b) in spans.items():
        lo,hi=marks[a],marks[b]
        mem=[v for t,v,_ in samples if lo[0]<=t<=hi[0] and v is not None]
        measures[stage]=dict(scores=hi[2]-lo[2],start_kib=lo[1],end_kib=hi[1],interval_peak_kib=max([lo[1],hi[1]]+mem),samples=len(mem))
    # A phase-local sampled peak is distinct from the process-wide resource high-water mark.
    record["diagnostic"]=dict(output_sha256=record["output_sha256"],phases=measures,peak_rss_kib=proc["rss_kib"],
                              binary=proc["executable_sha256"],snapshot_io=snapshot)
    if snapshot:
        states={}
        for state,f,kind in [("Final",run/"index.native","native"),("After forward prune",scratch/"forward.rows","rows"),
                             ("After reverse integration",scratch/"reverse.rows","rows")]:
            args=[bin_dir/"ggm_topology",kind,f,info["n"],info["entry"],"-","native",7]
            for count,source in zip(info["sizes"],shards):args.extend([count,source])
            log=out/(f.stem+"-topology.log")
            launch(args,log,threads,"parlay",record["smoke"])
            states[state]=dict(read_last(log),sha256=digest(f))
            if kind=="rows":f.unlink()
        record["topology_states"]=states

def read_last(path):
    return json.loads(path.read_text().splitlines()[-1])


def check_config(c,f):
    assert f['formal_config']=='pgim-multi-share-18x3-fp32' and f['precision']=='fp32'
    assert f['memberships']==f['nodes']
    assert f.get('ablation','Full / Default')==c.variant
    b=int(c.variant[5:]) if c.variant.startswith("ports") else 18
    a={"alpha100":1.0,"alpha110":1.1}.get(c.variant,1.05)
    assert abs(f['alpha']-a)<1e-6
    for field,v in dict(leaf=448,seeds=14,move=16,fanout=40,pool=512,seed=20261204,
                        native_floor=8,forward=36,reverse=0 if c.variant=='no-history-reverse' else 16,
                        witness_seeds=0 if c.variant=='no-seed-path' else 2,ports=b,per_port=3,
                        history=3*b,selection={"random":1,"all-centers":2}.get(c.variant,0)).items():
        assert f[field]==v,(field,f[field],v)
    assert 0<=f['witness_requests']<=f['nodes']*b and f['native_pairs']<=f['native_lanes']
