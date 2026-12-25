import struct, math
import numpy as np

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
