"""Independent exhaustive reference for formal single-home propagation and refinement."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np
from cpu_equivalence import native

MISSING = 2**32 - 1
SALT = 20261204
HEADER = struct.Struct("<6QiI3QdQ")


def mix(x):
    x = ((x ^ (x >> 16)) * 0x7feb352d) & MISSING
    x = ((x ^ (x >> 15)) * 0x846ca68b) & MISSING
    return x ^ (x >> 16)


def space(vectors, width):
    def assign(points, centers):
        # Independent direct squared distances. The fixtures use dyadic coordinates.
        return np.array([np.argmin(((centers - x)**2).sum(1)) for x in points])

    def train(points, k, salt):
        rng = np.random.RandomState(salt & MISSING)
        def strata(n, groups):
            result = []
            for i in range(groups):
                a, b = i*n//groups, (i+1)*n//groups
                result.append(a + int(rng.randint(0, 2**32, dtype=np.uint32)) % (b-a))
            return result
        sample = points[strata(len(points), min(len(points), 48*k))]
        centers = sample[strata(len(sample), k)].copy()
        for _ in range(2):
            labels = assign(sample, centers)
            for c in range(k):
                subset=sample[labels==c]
                if len(subset):
                    centers[c]=subset.sum(0)*np.float32(1/len(subset))
        return assign(points, centers)

    n=len(vectors)
    parent=train(vectors, math.ceil(math.sqrt(n/width)), SALT)
    leaves=[]
    for c in sorted(set(parent)):
        ids=np.where(parent==c)[0]
        labels=train(vectors[ids], math.ceil(len(ids)/width), SALT+2654435761*(int(c)+1))
        for f in sorted(set(labels)):
            members=ids[labels==f]
            parts=math.ceil(len(members)/max(1024,4*width))
            if parts>1:
                axis=int(np.argmax(np.abs(vectors[members[0]]-vectors[members[len(members)//2]])))
                members=np.array(sorted(members,key=lambda u:(vectors[u,axis],u)))
            for j in range(parts):
                leaves.append(sorted(int(u) for i,u in enumerate(members) if i*parts//len(members)==j))
    return leaves


def load_native(path):
    data=path.read_bytes()
    header=HEADER.unpack_from(data)
    _,_,n,stride,lab,vec,level,entry,*_=header
    rows, labels, vectors=[], [], []
    for i in range(n):
        p=HEADER.size+i*stride
        k=struct.unpack_from("<I",data,p)[0]
        rows.append(list(struct.unpack_from("<"+"I"*k,data,p+4)))
        labels.append(struct.unpack_from("<Q",data,p+lab)[0])
        vectors.append(np.frombuffer(data,"<f4",(lab-vec)//4,p+vec).copy())
    return rows,labels,np.array(vectors),entry


def read_trace(path):
    traces=defaultdict(list)
    for line in path.read_text().splitlines():
        phase,u,*args=line.split()
        assert int(u)==len(traces[phase])
        traces[phase].append([int(x.split(":")[0]) for x in args])
        if phase in ("offers","history"):
            traces[phase+"_d"].append([float.fromhex(x.split(":")[1]) for x in args])
    return traces


def reference(trace, x, edges, owners, width, entry):
    n=len(x)
    leaves=space(x,width)
    home=np.empty(n,dtype=np.int32)
    for c,ids in enumerate(leaves):home[ids]=c
    # Simultaneous reassignment using only provisional memberships.
    first = np.array([x[ids].mean(0) for ids in leaves])
    routed = [[] for _ in leaves]
    for u in range(n):
        a=int(home[u])
        options={a}|{int(home[v]) for v in edges[u][-16:]}
        def key(c):
            return (float(np.sum((x[u]-first[c])**2)), c!=a, c)
        routed[min(options,key=key)].append(u)
    leaves=[z for z in routed if z]
    for a,ids in enumerate(leaves):home[ids]=a
    shared = []
    for a,ids in enumerate(leaves):
        count=defaultdict(int)
        for u in ids:
            for v in edges[u][-40:]:
                if home[v]!=a:count[int(home[v])]+=1
        shared.append(set(sorted(count,key=lambda c:(-count[c],c))[:512]))
    def check(stage,u,expected):
        actual=trace[stage][u]
        if list(expected)!=actual:
            raise AssertionError((stage,u,list(expected)[:60],actual[:60]))
    d=((x[:,None,:]-x[None,:,:])**2).sum(2)  # exact for these integer/dyadic fixtures
    centers=np.stack([x[s].mean(0) for s in leaves])
    seeds=[]; limits=[]
    pairs=empty=0
    for u in range(n):
        c=int(home[u]);check("home",u,[c])
        members=leaves[c]
        pool=[v for v in members if owners[v]!=owners[u]]
        pairs+=sum(v>u for v in pool)
        limit=max(8,min(64,math.ceil(128*(len(members)-len(pool))/len(members))))
        limits.append(limit);check("limit",u,[limit])
        hits=sorted(pool,key=lambda v:(d[u,v],v))[:14]
        check("leafseed",u,hits)
        if not hits:
            empty+=1
            outside=np.where(owners!=owners[u])[0]
            size=min(len(outside),14)
            for i in range(size):
                lo=i*len(outside)//size; hi=(i+1)*len(outside)//size
                v=outside[lo+mix(SALT^mix(c)^mix(int(owners[u]))^mix(i))%(hi-lo)]
                hits.append(int(v))
            hits.sort(key=lambda v:(d[u,v],v))
        check("seed",u,hits);seeds.append(hits)
    hist=[]; incoming=[[] for _ in range(n)]; scanned=eligible=route_rounding=0
    for u in range(n):
        destinations=shared[int(home[u])] | {int(home[v]) for v in edges[u][-40:]}
        for v in seeds[u][:2]:
            destinations.add(int(home[v]))
            destinations.update(int(home[w]) for w in edges[v][-40:])
        destinations.discard(int(home[u]))
        cd=((centers-x[u])**2).sum(1)
        requests=sorted(destinations,key=lambda c:(cd[c],c))[:18]
        actual=trace["requests"][u]
        if actual!=requests:
            # SGEMM ranks norm(center)-2*dot. With large common offsets this can
            # reverse an almost tied pair relative to direct squared differences.
            assert len(set(actual))==len(requests)==len(actual) and set(actual)<=destinations
            eps=np.finfo(np.float32).eps
            gamma=4*x.shape[1]*eps/(1-4*x.shape[1]*eps)
            xf=x[u].astype(float)
            def estimate(c):
                cf=centers[c].astype(float)
                return ((cf-xf)**2).sum(), gamma*(np.abs(cf*cf).sum()+2*np.abs(cf*xf).sum())
            for k,a in enumerate(actual):
                for b in destinations-set(actual[:k+1]):
                    da,ea=estimate(a); db,eb=estimate(b)
                    assert da-db<=ea+eb and (not np.array_equal(centers[a],centers[b]) or a<b)
            route_rounding+=1
            requests=actual
        protected=[]; rest=[]; returned=[]
        for c in requests:
            pool=[v for v in leaves[c] if owners[v]!=owners[u]]
            scanned+=len(pool) if 2*len(pool)<=len(leaves[c]) else len(leaves[c])
            eligible+=len(pool)
            best=sorted(pool,key=lambda v:(d[u,v],v))[:3]
            returned+=best+[MISSING]*(3-len(best))
            protected+=best[:1];rest+=best[1:]
        check("offers",u,returned)
        def by(v):return d[u,v],v
        h=sorted(protected+rest,key=by)
        check("history",u,h)
        for phase, ids in (("offers_d",returned),("history_d",h)):
            assert all((math.isinf(val) if v==MISSING else val==d[u,v]) for v,val in zip(ids,trace[phase][u]))
        hist.append(h)
        for v in h[:16]:incoming[v].append(u)
    forward=[]; back=[[] for _ in range(n)]
    for u in range(n):
        check("reverse",u,incoming[u])
        by=lambda v:(d[u,v],v)
        pool=set(sorted(edges[u],key=by)[:limits[u]]+seeds[u]+hist[u]+incoming[u])-{u}
        keep=[]
        for v in sorted(pool,key=by):
            if all(np.float32(1.05)*d[v,w]>=d[u,v] for w in keep):
                keep.append(v)
                if len(keep)==36:break
        check("forward",u,keep);forward.append(keep)
        for v in keep:back[v].append(u)
    for u,actual in enumerate(trace["filled"]):
        keep=sorted(forward[u]); extra=[v for v in back[u] if v not in keep]; room=64-len(keep)
        if len(extra)>room:
            assert actual[:len(keep)]==keep and set(actual[len(keep):])==set(sorted(extra,key=lambda v:(d[u,v],v))[:room])
        else:check("filled",u,keep+extra)
    visited={entry}; todo=[entry]
    while todo:
        for v in trace["final"][todo.pop()]:
            if v not in visited:visited.add(v);todo.append(v)
    assert len(visited)==n
    return dict(nodes=n,leaves=len(leaves),seed_pairs=pairs,seedless=empty,native_pairs=eligible,native_lanes=scanned,route_rounding=route_rounding)


def fixture(folder,exe,case,sizes,dim,lea,kind,threads=3):
    rng=np.random.default_rng(1637+dim); parts=[]; owners=[]; xs=[]; edges=[]
    for sh,cnt in enumerate(sizes):
        a=rng.integers(-7,8,(cnt,dim)).astype("<f4")/8
        if kind=="ties":a.fill(0)
        if kind=="separated":a[:,0]+=np.float32(sh*12)
        if cnt>1:a[-1]=a[0]
        p=folder/f"{case}-part{sh}";native(p,a,relabel=(sh%2==0))
        row,labels,vec,_=load_native(p);offset=sum(sizes[:sh])
        for internal in np.argsort(labels):
            xs.append(vec[internal]);edges.append([offset+labels[j] for j in row[internal]])
        parts.append(p);owners.extend([sh]*cnt)
    x=np.array(xs);owners=np.array(owners);entry=min(7,len(x)-1)
    traces=[]; graphs=[]; stats=None
    for k in (1,threads,threads):
        name=f"{case}-{len(graphs)}";t=folder/(name+".trace");g=folder/(name+".native")
        env=dict(os.environ,OPENBLAS_NUM_THREADS="1",GGM_STAGE_TRACE=str(t))
        cmd=[str(exe),"--entry",str(entry),"--threads",str(k),"--test-leaf",str(lea),str(g),*map(str,parts)]
        proc=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,check=True,text=True)
        stats=json.loads(proc.stdout)
        traces.append(hashlib.sha256(t.read_bytes()).hexdigest());graphs.append(hashlib.sha256(g.read_bytes()).hexdigest())
        if len(graphs)==1:
            trace=read_trace(t)
            expected=reference(trace,x,edges,owners,lea,entry)
            assert all(stats[key]==value for key,value in expected.items() if key not in ("leaves","route_rounding"))
            assert stats["cells"]==expected["leaves"]
            adj,labels,vec,ep=load_native(g)
            assert labels==list(range(len(x))) and np.array_equal(vec,x) and ep==entry
            assert adj==trace["final"] and all(len(v)==len(set(v))<=64 and u not in v and all(0<=w<len(x) for w in v) for u,v in enumerate(adj))
        t.unlink();g.unlink()
    assert len(set(graphs))==len(set(traces))==1
    return dict(case=case,dimensions=dim,seed=SALT,threads=[1,threads,threads],**expected,graph=graphs[0],trace=traces[0],corrections=stats["repair_edges"])


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("binary",type=Path);args=p.parse_args()
    with tempfile.TemporaryDirectory() as t:
        folder=Path(t)
        for case,sizes,dim,width,kind in [
            ("tiny",[1,1],1,448,"ties"),("unequal",[1,2,87],7,12,"separated"),
            ("ties",[61,47,11],13,8,"ties"),("outer",[93,65,31,14],13,8,"random"),
            ("wide96",[64,35,2],96,19,"random"),("wide128",[53,23,1],128,20,"separated"),
            ("standard",[77,51,3],13,448,"random")]:
            print(json.dumps(fixture(folder,args.binary.resolve(),case,sizes,dim,width,kind)),flush=True)
