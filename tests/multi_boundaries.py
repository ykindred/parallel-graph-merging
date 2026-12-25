"""Smoke-test the production binaries. No large data, hardware timings, or network."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tests'))
from multi_final_oracle import load_native, native

def exercise(build,root,case,sizes,dim,mode):
    gen=np.random.default_rng(20261222+dim)
    base=[];parts=[]
    for i,n in enumerate(sizes):
        x=gen.standard_normal((n,dim),dtype=np.float32)
        if mode=='copies':
            x[:]=0
        if mode=='far':
            x[:,0]+=64*i
        f=root/f'{case}-{i}'
        native(f,x,relabel=bool(i%2),upper=(n>1 and i==0))
        _,labels,v,_=load_native(f)
        parts.append(f);base.extend(v[np.argsort(labels)])
    entry=min(len(base)-1,7)
    expected=None
    for trial,(cmd,threads) in enumerate([('ggm_merge_pgim_multi',1),('ggm_audit_multi_stages',3),
                                          ('ggm_merge_pgim_multi',4),('ggm_merge_pgim_multi',2)]):
        dest=root/f'{case}-{trial}.native'
        flags=[]
        argv=[build/cmd,'--entry',str(entry),'--threads',str(threads),*flags,dest,*parts]
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',GGM_STAGE_TRACE=str(root/'stage'))
        res=json.loads(subprocess.check_output(argv,text=True,env=env))
        n=len(base)
        assert res['nodes']==res['memberships']==n and res['precision']=='fp32'
        assert res['native_pairs']<=res['native_lanes'] and res['witness_requests']<=18*n
        assert (res['ports'],res['per_port'],res['history'],res['seeds'])==(18,3,54,14)
        assert abs(res['alpha']-1.05)<1.e-6 and res['move']==16 and res['pool']==512
        rows,lab,v,start=load_native(dest)
        assert lab==list(range(n)) and np.array_equal(base,v) and entry==start
        for u,row in enumerate(rows):
            assert len(set(row))==len(row)<=64 and u not in row and all(0<=v<n for v in row)
        seen={start};remaining=[start]
        while remaining:
            for v in rows[remaining.pop()]:
                if v not in seen:seen.add(v);remaining.append(v)
        assert len(seen)==n
        fingerprint=hashlib.sha256(dest.read_bytes()).hexdigest()
        if trial:assert fingerprint==expected, (case,cmd,threads)
        else:expected=fingerprint
    print(case,n,dim,res['cells'],res['witness_requests'],expected,flush=True)
    for bad in [[],['--entry',str(n)],['--entry','0','--ports','11'],
                ['--entry','0','--ports','33'],['--entry','0','--alpha-milli','800'],
                ['--entry','0','--test-leaf','16'],['--entry','0','--threads','0']]:
        badfile=root/'invalid-output'
        test=subprocess.run([build/'ggm_merge_pgim_multi',*bad,badfile,*parts],env=env,capture_output=True)
        assert test.returncode==1 and not badfile.exists(),str(bad)
    assert all(f.is_file() for f in parts)

def main(build):
    if not __debug__:raise RuntimeError("Enable Python assertions")
    cases=[('two',[1,1],1,'copies'),('ties',[1373,103,588,19],13,'copies'),
           ('tail',[1,7,13,200,597],23,'random'),('separated',[95,544,658],48,'far'),
           ('random8',[317]*8,96,'random'),('random50',[53]*50,96,'random'),
           ('sparse',[302,251,136],128,'random'),('hd',[144,149,242],768,'random'),
           ('wide',[78,139,266],1024,'random')]
    with tempfile.TemporaryDirectory() as d:
        for case in cases:exercise(build,Path(d),*case)
    print('Passed',len(cases),'fixtures, four independent builds and seven rejection checks each.')
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
