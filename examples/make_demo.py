"""Create two contiguous shards and held-out L2 queries. The seed fixes all vectors."""
import argparse
from pathlib import Path

import numpy as np


def write_vecs(path, array):
    records = np.empty((len(array), array.shape[1] + 1), dtype="<i4")
    records[:, 0] = array.shape[1]
    records[:, 1:] = array.view("<i4")
    records.tofile(path)


def generate(out, a, b, d, queries, seed):
    if min(a, b, d, queries) < 1 or a + b < 10:
        raise ValueError("need two nonempty shards and at least ten vectors")
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(a + b, d)).astype("<f4")
    query = rng.normal(size=(queries, d)).astype("<f4")
    truth = np.array([np.argsort(((base - q) ** 2).sum(axis=1), kind="stable")[:10]
                      for q in query], dtype="<i4")
    write_vecs(out / "base.fvecs", base)
    write_vecs(out / "queries.fvecs", query)
    write_vecs(out / "truth.ivecs", truth)
    (out / "sizes.txt").write_text(f"{a} {b}\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--size-a", type=int, default=768)
    p.add_argument("--size-b", type=int, default=2304)
    p.add_argument("--dimension", type=int, default=32)
    p.add_argument("--queries", type=int, default=128)
    p.add_argument("--seed", type=int, default=11)
    args = p.parse_args()
    generate(args.out, args.size_a, args.size_b, args.dimension, args.queries, args.seed)
