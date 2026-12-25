"""Create an operation matrix with the pinned RNSM clustered-shard planner."""
import argparse
from collections import deque
import hashlib
import json
import math
import subprocess
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiment"))
from formal.memory import CoreMemory

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"third_party"/"rgtm"))
from centroid_2hopgraph import build_two_hop_graph


def validate(matrix, degree):
    n = len(matrix)
    nbr = [np.flatnonzero(row).tolist() for row in matrix]
    maximum = max(map(len, nbr))
    diameter = 0
    for i in range(n):
        levels = {i: 0}
        queue = deque([i])
        while queue:
            u = queue.popleft()
            for v in nbr[u]:
                if v not in levels:
                    levels[v] = levels[u]+1
                    queue.append(v)
        if len(levels) != n:
            raise ValueError("disconnected official operation graph")
        diameter = max(diameter, max(levels.values()))
    if maximum > degree or diameter > 2:
        raise ValueError(f"official graph violates bounds: degree {maximum}/{degree}, diameter {diameter}/2")
    return dict(edges=sum(map(len,nbr))//2, maximum_degree=maximum, diameter=diameter)


def plan(centroids, degree):
    n = len(centroids)
    if n < 3 or degree < 1 or n > 1+degree*degree:
        raise ValueError("infeasible degree/diameter-2 bound or unsupported shard count")
    # The authors use FAISS IndexFlatL2 with float32 centroids and squared L2 costs.
    costs = np.empty((n,n), dtype="<f4")
    for i in range(n):
        delta = centroids[i]-centroids[i:]
        costs[i,i:] = np.einsum("ij,ij->i",delta,delta)
        costs[i:,i] = costs[i,i:]
    if not np.isfinite(costs).all() or np.any(costs[np.triu_indices(n,1)]<=0):
        raise ValueError("non-finite or coincident centroids cannot encode official weighted edges")
    matrix = build_two_hop_graph(costs, degree).astype("<f4")
    return matrix, validate(matrix, degree)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("centroids",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--max-degree",type=int)
    p.add_argument("--execute",nargs=argparse.REMAINDER,help="ggm_mos DIM THREADS OUTPUT SHARD ...")
    a=p.parse_args()
    blob=a.centroids.read_bytes()
    if len(blob)<8: raise ValueError("empty centroids")
    width=int(np.frombuffer(blob, dtype="<u4",count=1)[0])
    if not width: raise ValueError("zero centroid dimension")
    raw=np.frombuffer(blob,dtype="<u4").reshape(-1,width+1)
    if not np.all(raw[:,0]==width): raise ValueError("inconsistent centroid dimensions")
    centroids=raw[:,1:].view("<f4")
    n=len(centroids)
    degree=a.max_degree if a.max_degree is not None else 4*math.ceil(math.sqrt(n))+1
    memory = CoreMemory()
    tick=time.perf_counter()
    matrix,report=plan(centroids,degree)
    seconds=time.perf_counter()-tick
    memory.finish()
    result=np.empty((n,n+1),dtype="<u4")
    result[:,0]=n
    result[:,1:]=matrix.view("<u4")
    with a.output.open("xb") as stream:
        result.tofile(stream)
    print(json.dumps(dict(author_revision="854e68eb8065b2fc70dbade3384030fcf5808476",
        centroids_sha256=hashlib.sha256(blob).hexdigest(),shards=n,degree_bound=degree,
        planning_seconds=seconds,order=str(a.output),**report)),flush=True)
    if a.execute:
        subprocess.run([a.execute[0],"--weighted-order",str(a.output),"--max-degree",str(degree),
                        "--planning-seconds",str(seconds),*a.execute[1:]],check=True)


if __name__=="__main__":
    main()
