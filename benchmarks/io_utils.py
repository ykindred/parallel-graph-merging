"""I/O and fingerprints for the little-endian paper artifact."""
import csv
import hashlib
import json
import os
import struct
import subprocess
import time
from pathlib import Path

import numpy as np

HEADER = struct.Struct("<6QiI3QdQ")


def now():
    return time.clock_gettime(time.CLOCK_MONOTONIC_RAW)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def table(path, rows):
    if rows:
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def matrix(path, floating=True):
    data = np.memmap(path, dtype="<i4", mode="r")
    dim = int(data[0])
    if dim < 1 or data.size % (dim + 1):
        raise ValueError(f"invalid vecs dimensions in {path}")
    records = data.reshape(-1, dim + 1)
    if not np.all(records[:, 0] == dim):
        raise ValueError(f"variable dimensions in {path}")
    return records[:, 1:].view("<f4" if floating else "<i4")


def header(path):
    with path.open("rb") as f:
        h = HEADER.unpack(f.read(HEADER.size))
    if h[0] or h[8:11] != (32, 64, 32) or h[5] != 260 or h[3] != h[4]+8 or not 0 < h[2] <= h[1]:
        raise ValueError(f"unsupported native header in {path}")
    return {"n": h[2], "d": (h[4]-h[5])//4, "level": h[6], "entry": h[7]}


def check_sources(data, sources, sizes):
    base = matrix(data / "base.fvecs")
    if sum(sizes) != len(base):
        raise ValueError("base vector count differs from sizes.txt")
    offset, meta = 0, []
    for i, count in enumerate(sizes):
        path = sources / f"source{i}.native"
        m = header(path)
        if (m["n"], m["d"]) != (count, base.shape[1]):
            raise ValueError("source size/dimension differs from the dataset")
        stride = 268 + m["d"]*4
        records = np.memmap(path, mode="r", dtype=np.uint8, offset=96, shape=(count, stride))
        labels = records[:, -8:].copy().view("<u8").reshape(-1)
        if not np.array_equal(labels, np.arange(count)):
            raise ValueError("the paper benchmark requires frozen identity ordering")
        for start in range(0, count, 2048):
            end = min(start+2048, count)
            vec = records[start:end, 260:-8].copy().view("<f4")
            if not np.array_equal(base[offset+start:offset+end].view("<i4"), vec.view("<i4")):
                raise ValueError("source coordinates do not match global base order")
        meta.append({**m, "sha256": sha(path)})
        offset += count
    return meta


class Commands:
    def __init__(self, root):
        self.root = root

    def run(self, name, argv, env=None, cpu=None):
        argv = [str(x) for x in argv]
        if cpu is not None:
            argv = ["taskset", "-c", str(cpu), *argv]
        start = now()
        log = self.root / (name + ".log")
        with log.open("x") as f:
            proc = subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})})
        elapsed = now() - start
        with (self.root/"commands.jsonl").open("a") as f:
            f.write(json.dumps(dict(name=name, command=argv, env=env or {}, seconds=elapsed, exit=proc.returncode))+"\n")
        if proc.returncode:
            raise RuntimeError(f"{name} exited with {proc.returncode}: {log}\n{log.read_text()[-1000:]}")
        return log, elapsed
