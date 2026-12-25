"""Build official NSG or DiskANN reference graphs, using contiguous halves in input order."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from io_utils import matrix, sha


def write_fvecs(path, x, padded_dimension):
    with path.open("xb") as out:
        for lo in range(0, len(x), 4096):
            block = x[lo:lo+4096]
            rows = np.zeros((len(block), padded_dimension+1), dtype="<f4")
            rows[:, 0].view("<i4")[:] = padded_dimension
            rows[:, 1:1+x.shape[1]] = block
            rows.tofile(out)


def write_knn(path, x, threads):
    import faiss
    faiss.omp_set_num_threads(threads)
    k = min(100, len(x)-1)
    flat = faiss.IndexFlatL2(x.shape[1])
    if len(x) <= 10000:
        index = flat
        label = "exact"
    else:
        cells = int(np.sqrt(len(x)))
        index = faiss.IndexIVFFlat(flat, x.shape[1], cells)
        index.cp.seed = 20261120
        index.cp.niter = 12
        rng = np.random.default_rng(20261120)
        sample = rng.choice(len(x), min(len(x), 48*cells), replace=False)
        index.train(x[sample])
        index.nprobe = 12
        label = f"IVFFlat lists={cells} nprobe=12"
    index.add(x)
    with path.open("xb") as out:
        for lo in range(0, len(x), 1024):
            _, ids = index.search(x[lo:lo+1024], k+1)
            rows = np.empty((len(ids), k+1), dtype="<u4")
            rows[:, 0] = k
            for i, found in enumerate(ids):
                keep = found[(found >= 0) & (found != lo+i)][:k]
                if len(keep) != k:
                    raise ValueError("not enough valid kNN candidates")
                rows[i, 1:] = keep
            rows.tofile(out)
    return label


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["nsg", "vamana"])
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--nsg-builder", type=Path)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--degree", type=int)
    p.add_argument("--parts", nargs="+", choices=["a", "b", "full"], default=["a", "b", "full"])
    a = p.parse_args()
    if a.degree is None:
        a.degree = 32 if a.kind == "nsg" else 64
    a.out.mkdir(exist_ok=True, parents=True)
    vectors = matrix(a.base)
    n = len(vectors)
    intervals = {"a": (0,n//2), "b": (n//2,n), "full": (0,n)}
    for name in a.parts:
        lo,hi = intervals[name]
        folder = a.out / name
        folder.mkdir()  # Each build owns its outputs.
        x = np.ascontiguousarray(vectors[lo:hi])
        graph = folder / "graph"
        start = time.monotonic()
        meta = dict(kind=a.kind, begin=lo, end=hi, dimension=x.shape[1], degree=a.degree,
                    threads=a.threads, cpus=sorted(os.sched_getaffinity(0)), base_sha256=sha(a.base))
        if a.kind == "nsg":
            if not a.nsg_builder:
                p.error("--nsg-builder is required for NSG")
            fvecs = folder / "source.fvecs"
            dim = (x.shape[1] + 15)//16*16
            write_fvecs(fvecs, x, dim)
            knn = folder / "knn.ivecs"
            label = write_knn(knn, x, a.threads)
            builder = [str(a.nsg_builder), str(fvecs), str(knn), "100", str(a.degree), "500", str(graph)]
            with (folder/"build.log").open("x") as log:
                subprocess.run(builder, stdout=log, stderr=subprocess.STDOUT, check=True)
            meta.update(knn=label, k=min(100,len(x)-1), L=100, C=500, padded_dimension=dim, command=builder)
        else:
            import diskannpy
            diskannpy.build_memory_index(data=x, distance_metric="l2", index_directory=str(folder),
                                        complexity=200, graph_degree=a.degree, alpha=1.2,
                                        num_threads=a.threads, index_prefix="graph")
            meta.update(L=200, alpha=1.2, builder="diskannpy==0.7.0")
        meta.update(build_wall_s=time.monotonic()-start, graph_sha256=sha(graph))
        (folder/"manifest.json").write_text(json.dumps(meta, indent=2)+"\n")
        print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
