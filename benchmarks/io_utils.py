"""I/O and fingerprints for the little-endian paper artifact."""
from pathlib import Path
import hashlib
import numpy as np
def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def matrix(path, floating=True):
    data = np.memmap(path, dtype="<i4", mode="r")
    dim = int(data[0])
    if dim < 1 or data.size % (dim + 1):
        raise ValueError(f"invalid vecs dimensions in {path}")
    records = data.reshape(-1, dim + 1)
    if not np.all(records[:, 0] == dim):
        raise ValueError(f"variable dimensions in {path}")
    return records[:, 1:].view("<f4" if floating else "<i4")
