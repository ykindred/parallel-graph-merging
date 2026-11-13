"""Verify a migrated binary against archived index, algorithm counters and panel-A query fingerprints."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"benchmarks"))
from io_utils import Commands, sha, write_json
from run import query_rows


def verify(p):
    oracle=json.loads((ROOT/"tests/frozen.json").read_text())[p.case]
    p.out.mkdir(parents=True,exist_ok=False)
    cmd=Commands(p.out)
    sources=[p.sources/f"source{i}.native" for i in (0,1)]
    if [sha(s) for s in sources]!=oracle["source_sha"]:
        raise ValueError("source hash mismatch")
    report={"case":p.case,"bin":sha(p.bin_dir/"ggm_merge"),"graphs":{}}
    policies=[("paper","base",[])]
    if p.all_paths:
        for route in ("dense","sparse"):
            for queue in ("0","1"):
                policies.append((route+"-"+queue,"base",["--receiver",route,"--overflow-only",queue]))
        if "alpha" in oracle:
            policies.append(("relaxed","alpha",["--pruning","relaxed"]))
    for name,key,opts in policies:
        index=p.out/"test.native"
        log,_=cmd.run(name,[p.bin_dir/"ggm_merge",*sources,index,*opts])
        actual=json.loads(log.read_text())
        actual["sha256"]=sha(index)
        expected=oracle[key]
        for field,value in expected.items():
            if actual[field]!=value:
                raise AssertionError((p.case,name,field,value,actual[field]))
        report["graphs"][name]={k:actual[k] for k in [*expected,"core_seconds","sparse","overflow_rows","recipient_rows"]}
        if name=="paper" and p.panel is not None:
            q=oracle["query"]
            args=[index,p.panel,"--limit",q["count"],*q["efs"]]
            log,_=cmd.run("work",[p.bin_dir/"ggm_query_work",*args])
            fields=np.zeros((len(q["efs"]),q["count"],5),dtype="<u8")
            seen=np.zeros(fields.shape[:2],dtype=bool)
            with log.open() as f:
                for line in f:
                    if line.startswith("W,"):
                        _,ef,i,*row=line.split(",")
                        j=q["efs"].index(int(ef));i=int(i)
                        if seen[j,i]:raise AssertionError("duplicate query")
                        seen[j,i]=True
                        fields[j,i,:]=list(map(int,row))
            fingerprint=hashlib.sha256(fields.tobytes()).hexdigest()
            if not seen.all() or fingerprint!=q["work_sha256"]:
                raise AssertionError("per-query answer, hit or work fingerprint mismatch")
            log,_=cmd.run("time",[p.bin_dir/"ggm_query",*args])
            if {str(ef):str(row[3]) for ef,row in query_rows(log).items()}!=q["timed_digest"]:
                raise AssertionError("uninstrumented ordered answers differ")
            report["query"]={"queries":q["count"],"efs":q["efs"],"verified_rows":int(seen.sum()),"work_sha256":fingerprint}
        index.unlink()
    write_json(p.out/"verified.json",report)
    print(p.out/"verified.json")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",required=True)
    parser.add_argument("--sources",type=Path,required=True)
    parser.add_argument("--panel",type=Path)
    parser.add_argument("--bin-dir",type=Path,default=ROOT/"build")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--all-paths",action="store_true")
    verify(parser.parse_args())
