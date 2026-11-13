import hashlib
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"examples"))
sys.path.insert(0,str(ROOT/"benchmarks"))
from make_demo import generate
from io_utils import HEADER, matrix
from run import matched

BIN=Path(sys.argv[1])
API=Path(sys.argv[2])


def run(*args, success=True):
    r=subprocess.run(args,capture_output=True,text=True)
    if (r.returncode==0)!=success:
        raise AssertionError((args,r.stdout,r.stderr))
    return r.stdout


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def contents(p):
    raw=p.read_bytes()
    h=HEADER.unpack_from(raw)
    n,stride=h[2:4]
    buf=np.frombuffer(raw, dtype=np.uint8,count=n*stride,offset=96).reshape(n,stride)
    adj=buf[:,:260].copy().view("<u4")
    edges=[tuple(map(int,r[1:1+r[0]])) for r in adj]
    vectors=buf[:,260:-8].copy().view("<f4")
    assert sum(map(len,edges))==sum(len(set(r)) for r in edges)
    assert all(max(r,default=0)<n and len(r)<=64 and u not in r for u,r in enumerate(edges))
    assert np.array_equal(buf[:,-8:].copy().view("<u8")[:,0],np.arange(n))
    return edges,vectors,h


def small_flat(path,x):
    n,d=x.shape
    stride=268+d*4
    header=HEADER.pack(0,n,n,stride,stride-8,260,0,0,32,64,32,1/np.log(32),40)
    rows=bytearray(n*stride)
    for u,v in enumerate(x):
        if n>1: struct.pack_into("<II",rows,u*stride,1,(u+1)%n)
        rows[u*stride+260:u*stride+260+d*4]=v.astype("<f4").tobytes()
        struct.pack_into("<Q",rows,(u+1)*stride-8,u)
    path.write_bytes(header+rows+bytes(n*4))


def main(p):
    d=p/"demo";generate(d,96,256,20,24,11)
    src=p/"src";run(BIN/"ggm_sources","build",d,src,"11")
    a,b=src/"source0.native",src/"source1.native"
    output=p/"out.native"
    def merge(x=a,y=b,*args):
        return json.loads(run(BIN/"ggm_merge",x,y,output,*args))
    stats=merge()
    assert [stats[k] for k in ("active","history","rounds","forward_capacity","capacity","active_shard")]==[8,40,4,32,64,0]
    initial=digest(output)
    edges,x,_=contents(output)
    assert np.array_equal(x,matrix(d/"base.fvecs"))
    assert stats["output_edges"]==sum(map(len,edges))
    for routing in ["sparse","dense"]:
        for queue in ["0","1"]:
            other=merge(a,b,"--receiver",routing,"--overflow-only",queue)
            assert digest(output)==initial
            assert all(other[k]==stats[k] for k in ("gemm_pairs","propagation_distances","forward_distances","reverse_distances"))
    run(API,a,b,p/"api.native")
    assert digest(p/"api.native")==initial
    timing=run(BIN/"ggm_query",output,d,"16","32").splitlines()
    diagnostic=run(BIN/"ggm_query_work",output,d,"16","32").splitlines()
    assert [r.split(",")[-1] for r in timing if r.startswith("Q,")]==[r.split(",")[-1] for r in diagnostic if r.startswith("Q,")]
    assert len([r for r in diagnostic if r.startswith("W,")])==48
    st=merge(b,a);rev,y,_=contents(output)
    assert st["active_shard"]==1 and np.array_equal(y,np.concatenate((x[96:],x[:96])))
    new=lambda u:256+u if u<96 else u-96
    assert all(tuple(new(v) for v in row)==rev[new(u)] for u,row in enumerate(edges))
    z=merge(a,b,"--rounds","0");assert z["propagation_distances"]==0
    z=merge(a,b,"--pruning","relaxed");s=digest(output)
    merge(a,b,"--pruning","relaxed","--receiver","sparse","--overflow-only","0");assert s==digest(output)
    # One vertex and tied coordinates also exercise duplicate proposals over multiple trees.
    tied=p/"tied";singleton=p/"single"
    small_flat(tied,np.zeros((24,7),dtype="f"));small_flat(singleton,np.zeros((1,7),dtype="f"))
    for args in ((),("--trees","2"),("--leaf","256")):
        merge(singleton,tied,*args);contents(output)
    # Bulk copying input payloads must not leak unused native adjacency slots into the graph.
    # Use tied coordinates on both sides, across the two specialization sizes and the fallback.
    for dim in (100,128,129):
        left,right=p/"left",p/"right"
        for path,n in ((left,64),(right,77)):
            x=(np.arange(n*dim).reshape(n,dim)%9).astype("<f4")
            x[::3]=0
            small_flat(path,x)
        merge(left,right);canonical=output.read_bytes()
        for path in (left,right):
            native=bytearray(path.read_bytes());header=HEADER.unpack_from(native)
            for u in range(header[2]):
                row=96+u*header[3]
                degree=struct.unpack_from("<I",native,row)[0]
                start=row+4*(1+degree)
                native[start:row+260]=bytes([0xa5])*(row+260-start)
            path.write_bytes(native)
        merge(left,right)
        assert output.read_bytes()==canonical
    a2=p/"flat";small_flat(a2,np.arange(84,dtype="f").reshape(12,7))
    merge(a2,tied);expected=digest(output)
    # Permute internal rows of a flat source while keeping external identity and graph order.
    raw=bytearray(a2.read_bytes());h=list(HEADER.unpack_from(raw));stride=h[3]
    ids=list(reversed(range(12)))
    h[7]=ids[h[7]];raw[:96]=HEADER.pack(*h)
    old=bytes(raw)
    for i,old_id in enumerate(ids):
        off=96+i*stride;raw[off:off+stride]=old[96+old_id*stride:96+(old_id+1)*stride]
        near=struct.unpack_from("<I",raw,off+4)[0];struct.pack_into("<I",raw,off+4,ids[near])
    perm=p/"perm";perm.write_bytes(raw);merge(perm,tied);assert digest(output)==expected
    base=a2.read_bytes()
    edits=[(96,65),(96+4,12),(96+4,0),(96,2),(96+260,0x7fc00000),(96+stride+stride-8,0),(48,1)]
    for pos,val in edits:
        bad=bytearray(base);struct.pack_into("<I",bad,pos,val)
        if pos==96 and val==2: struct.pack_into("<I",bad,104,1)
        corrupt=p/"bad";corrupt.write_bytes(bad)
        run(BIN/"ggm_merge",corrupt,tied,output,success=False);assert digest(output)==expected
    for raw in (base[:12],base[:-1],base+b"x"):
        corrupt.write_bytes(raw);run(BIN/"ggm_merge",corrupt,tied,output,success=False)
    for args in (("--rounds","-1"),("--leaf","17"),("--alpha","nan"),("--invalid","0")):
        run(BIN/"ggm_merge",a,b,output,*args,success=False)
    run(BIN/"ggm_merge",a,a2,output,success=False)
    run(BIN/"ggm_merge",a,b,a,success=False)
    curve=[dict(method="x",ef=i,recall=r,latency_s=l,distances=i,expanded=i,scanned=i) for i,r,l in [(10,.8,1),(20,.9,2),(30,.88,3)]]
    rows=list(matched(curve,[.99,.89]))
    assert rows[0]["qps"] is None and len(rows)==3 and rows[1]["ef_lo"]==10 and rows[2]["ef_lo"]==20


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as path:
        main(Path(path))
