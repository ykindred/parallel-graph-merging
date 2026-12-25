"""Use pinned publisher IDs when the base and query protocol matches; score final FP32 rows in FP64."""

from pathlib import Path
import struct
import numpy as np
from scipy.spatial.distance import cdist


def published_ids(protocol, base_path, official_file, count, digest):
    if protocol["gt_kind"] == "hdf5_neighbors":
        if official_file is not None:
            raise ValueError("GloVe publisher truth is embedded in the pinned HDF5 file")
        import h5py

        with h5py.File(base_path, "r") as f:
            if f.attrs.get("distance") != "angular" or f["train"].shape != (
                protocol["n"],
                protocol["dim"],
            ):
                raise ValueError("unexpected GloVe HDF5 geometry or shape")
            return np.asarray(f["neighbors"][:count], dtype=np.int64), digest(base_path)
    if official_file is None:
        return None, None
    path = Path(official_file)
    if protocol["gt_kind"] != "bigann_ids" or digest(path) != protocol["gt_hash"]:
        raise ValueError("official GT does not identify this published dataset")
    with path.open("rb") as f:
        rows, k = struct.unpack("<II", f.read(8))
    if rows != 10000 or k != 100 or count > rows or path.stat().st_size != 8 + 8 * rows * k:
        raise ValueError("invalid Big ANN ID/distance file")
    return (
        np.asarray(np.memmap(path, "<u4", "r", offset=8, shape=(rows, k))[:count], dtype=np.int64),
        protocol["gt_hash"],
    )


def ground_truth(x, q, protocol, base_path, official_file, threads, smoke, exact, digest):
    candidates, checksum = (
        (None, None) if smoke else published_ids(protocol, base_path, official_file, len(q), digest)
    )
    if candidates is None:
        ids, dist = exact(x, q, threads)
        return ids, dist, {"method": "exhaustive_fp64", "source_sha256": None}
    if (
        candidates.ndim != 2
        or candidates.shape[0] != len(q)
        or candidates.shape[1] <= 10
        or (candidates < 0).any()
        or (candidates >= len(x)).any()
    ):
        raise ValueError("invalid publisher candidate rows")
    ids = np.empty((len(q), 10), dtype="<u4")
    dist = np.empty((len(q), 10), dtype="<f8")
    ambiguous = []
    for i, row in enumerate(candidates):
        if len(np.unique(row)) != len(row):
            raise ValueError("duplicate publisher GT ID")
        ds = cdist(q[i : i + 1].astype("d"), x[row].astype("d"), "sqeuclidean")[0]
        order = np.lexsort((row, ds))
        idx = order[:10]
        ids[i] = row[idx]
        dist[i] = ds[idx]
        # Floating publisher scores and truncation of a large tie can hide canonical IDs.
        if ds[order[-1]] - ds[idx[-1]] <= 1e-5 * max(1.0, ds[order[-1]]):
            ambiguous.append(i)
    probes = np.unique([0, len(q) // 2, len(q) - 1])
    controls = np.unique(np.r_[probes, np.asarray(ambiguous, dtype=int)])
    e, s = exact(x, q[controls], threads)
    for j, i in enumerate(controls):
        if i not in ambiguous and not np.array_equal(ids[i], e[j]):
            raise ValueError("publisher GT disagrees with exhaustive FP64 validation")
        ids[i], dist[i] = e[j], s[j]
    return (
        ids,
        dist,
        dict(
            method="publisher_top100_reranked_fp64",
            source_sha256=checksum,
            exhaustive_query_ids=controls.tolist(),
            ambiguous_queries=len(ambiguous),
        ),
    )
