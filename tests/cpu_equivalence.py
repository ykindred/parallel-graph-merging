"""RAM-only CPU regression against a previous validation build.

Build ggm_merge_cpu and ggm_merge_cpu_validate, then run:
  python3 tests/cpu_equivalence.py --reference PREVIOUS_VALIDATION_BUILD --candidate NEW --validate CHECK
Requires Linux and numpy. All native indexes and per-round states live in memfd.
"""
import argparse,json,math,os,pathlib,resource,struct,subprocess,tempfile
import numpy as np

class MemoryFiles:
    def __init__(self):
        self.directory=tempfile.TemporaryDirectory(prefix='ggm_cpu_test_')
        self.root=pathlib.Path(self.directory.name);self.fds={}
    def pin(self,name):
        path=self.root/name;fd=os.memfd_create('ggm_'+name,os.MFD_CLOEXEC)
        path.symlink_to(f'/proc/{os.getpid()}/fd/{fd}');self.fds[path]=fd;return path
    def close(self):
        for fd in self.fds.values():os.close(fd)
        self.fds.clear();self.directory.cleanup()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

def native(path,vectors,*,relabel=False,upper=False):
    n,dim=vectors.shape;stride=268+dim*4;label=260+dim*4
    header=struct.pack('<6QiI3QdQ',0,n,n,stride,label,260,int(upper),0,32,64,32,1/math.log(32),200)
    rows=np.zeros((n,stride),np.uint8)
    distance=np.maximum(0,(vectors*vectors).sum(1)[:,None]+(vectors*vectors).sum(1)[None,:]-2*(vectors@vectors.T))
    np.fill_diagonal(distance,np.inf);k=min(n-1,64)
    neighbors=np.argsort(distance,axis=1,kind='stable')[:,:k].astype('<u4')
    for i in range(n):
        rows[i,:4]=np.frombuffer(struct.pack('<I',k),np.uint8)
        rows[i,4:4+4*k]=neighbors[i].view(np.uint8)
        rows[i,260:label]=vectors[i].view(np.uint8)
        rows[i,label:label+8]=np.frombuffer(struct.pack('<Q',n-1-i if relabel else i),np.uint8)
    with path.open('wb') as f:
        f.write(header);rows.tofile(f)
        if upper:f.write(struct.pack('<I',132)+bytes(132))
        np.zeros(n-int(upper),'<u4').tofile(f)

def run(binary,first,second,out,options,env=None):
    args=[str(binary),str(first),str(second),str(out),*map(str,options)]
    result=subprocess.run(args,env=env,capture_output=True,text=True)
    if result.returncode:raise RuntimeError(result.stderr or result.stdout or str(args))
    return json.loads(next(x for x in reversed(result.stdout.splitlines()) if x.startswith('{')))

def identical(a,b):
    if a.stat().st_size!=b.stat().st_size:return False
    with a.open('rb') as f,b.open('rb') as g:
        while True:
            x=f.read(8<<20);y=g.read(8<<20)
            if x!=y:return False
            if not x:return True

COUNTERS=['gemm_pairs','propagation_proposals','propagation_unique','propagation_distances',
          'propagation_cache_hits','forward_distances','reverse_distances','output_edges']
def compare(ram,first,second,reference,candidate,validator,options,tag,reference_options=(),legacy_reference=False):
    ref=ram.pin(tag+'_reference.native');trace=ram.pin(tag+'_reference.trace')
    out=ram.pin(tag+'_candidate.native');checked=ram.pin(tag+'_checked.native')
    ref_env=os.environ.copy();ref_env.pop('GGM_TRACE_REFERENCE',None)
    ref_env['GGM_TRACE_OUTPUT']=str(trace)
    trace_args=['--trace-output',trace] if legacy_reference else []
    baseline=run(reference,first,second,ref,[*options,*reference_options,*trace_args],ref_env)
    env=os.environ.copy();env.pop('GGM_TRACE_OUTPUT',None);env['GGM_TRACE_REFERENCE']=str(trace)
    diagnostic=run(validator,first,second,checked,options,env)
    production=run(candidate,first,second,out,options)
    assert identical(ref,checked) and identical(ref,out),'native records differ'
    for key in COUNTERS:
        assert diagnostic[key]==production[key],key
        if key in ('gemm_pairs','forward_distances','reverse_distances','output_edges'):
            assert baseline[key]==production[key],key
    for result in (baseline,production):
        assert result['propagation_unique']==result['propagation_distances']+result['propagation_cache_hits']
        assert result['propagation_unique']<=result['propagation_proposals']
    for key in ('propagation_proposals','propagation_unique','propagation_distances'):
        assert production[key]<=baseline[key],key
    for p in [ref,trace,out,checked]:
        p.unlink();os.close(ram.fds.pop(p))
    return production

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['reference','candidate','validate']:p.add_argument('--'+name,type=pathlib.Path,required=True)
    p.add_argument('--threads',type=int,default=64);p.add_argument('--legacy-reference',action='store_true',help='Reference uses the older --trace-output CLI');a=p.parse_args()
    a.reference=a.reference.resolve();a.candidate=a.candidate.resolve();a.validate=a.validate.resolve()
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    os.environ.update(GGM_RAM_ONLY='1',PARLAY_NUM_THREADS=str(a.threads),OMP_NUM_THREADS=str(a.threads),OPENBLAS_NUM_THREADS='1')
    rng=np.random.default_rng(20261117)
    cases=[(256,384,96,False,[]),(384,256,7,False,['--receiver','sparse']),
           (256,384,128,True,['--receiver','dense','--trees',2,'--leaf',256]),
           (256,384,96,False,['--rounds',0]),(256,384,96,False,['--source-neighbors',0]),
           (256,384,96,False,['--target-expansions',0,'--pruning','relaxed']),
           (12,16,96,False,[]),
           (12,384,7,False,['--rounds',0,'--receiver','sparse']),
           (384,12,7,False,['--rounds',0,'--receiver','sparse']),
           (63,129,96,False,['--rounds',32]),
           (65,127,128,False,['--rounds',8,'--trees',2])]
    with MemoryFiles() as ram:
        for i,(na,nb,dim,cosine,extra) in enumerate(cases):
            v=rng.standard_normal((na+nb,dim),dtype=np.float32);v[1]=v[0];v[na+3]=v[0]
            # Saturated ties stress stable history merging; sizes straddle layout blocks.
            if i==9:v.fill(0)
            if i==10:v=np.rint(v).astype(np.float32)
            if cosine:v/=np.linalg.norm(v,axis=1,keepdims=True)
            first=ram.pin(f'A{i}.native');second=ram.pin(f'B{i}.native')
            # Exercise entry/label remapping and untouched target rows in both shard orders.
            native(first,v[:na],relabel=i>=7)
            native(second,v[na:],relabel=i>=7,upper=i>=7)
            r=compare(ram,first,second,a.reference,a.candidate,a.validate,['--threads',a.threads,*extra],str(i),legacy_reference=a.legacy_reference)
            print(json.dumps(dict(case=i,dimension=dim,equal=True,distances=r['propagation_distances'])),flush=True)
    print('CPU round states and native records match; work accounting verified.')
if __name__=='__main__':main()
