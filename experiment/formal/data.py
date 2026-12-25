"""Stream canonical vectors, exact FP64 ground truth, and reproducible physical shard layouts."""

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import numpy as np


from .protocol import (
    MARCO_REV,
    cache_key,
    check_panel,
    check_prefix,
    definition,
    panel_content_key,
    preparation_version,
)
from .official_truth import ground_truth


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def mapping_digest(layout):
    """Identify both the physical row permutation and its partition boundaries."""
    h = hashlib.sha256(b"PGIM shard mapping v1\0")
    h.update(bytes.fromhex(layout["sha256"]["original.u32"]))
    h.update(np.asarray(layout["sizes"], dtype="<u8").tobytes())
    return h.hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


@contextmanager
def fresh(path):
    """Publish only a complete preparation. Never overwrite a previous panel."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".preparing-") as tmp:
        inner = Path(tmp) / "data"
        inner.mkdir()
        yield inner
        inner.rename(path)


def source(path, key=None):
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path, mmap_mode="r", allow_pickle=False)
    if path.suffix in (".fbin", ".bin", ".u8bin"):
        dtype = "u1" if path.suffix == ".u8bin" else "<f4"
        with path.open("rb") as f:
            n, d = struct.unpack("<II", f.read(8))
        if path.stat().st_size != 8 + n * d * np.dtype(dtype).itemsize:
            raise ValueError("invalid binary matrix length")
        return np.memmap(path, dtype, mode="r", offset=8, shape=(n, d))
    if path.suffix in (".fvecs", ".bvecs", ".ivecs"):
        dtype = {".fvecs": "<f4", ".ivecs": "<i4", ".bvecs": "u1"}[path.suffix]
        with path.open("rb") as f:
            (d,) = struct.unpack("<I", f.read(4))
        record = np.dtype([("d", "<u4"), ("x", dtype, (d,))])
        if not d or path.stat().st_size % record.itemsize:
            raise ValueError("invalid vecs record length")
        rows = np.memmap(path, record, mode="r")
        if not np.all(rows["d"] == d):
            raise ValueError("inconsistent vector dimensions")
        return rows["x"]
    if path.suffix in (".hdf5", ".h5"):
        import h5py

        return h5py.File(path, "r")[key]
    raise ValueError("expected npy, fbin, fvecs, bvecs or an HDF5 dataset")


def vecs(f, x, dtype="<f4"):
    d = x.shape[1]
    rows = np.empty(len(x), dtype=[("dim", "<u4"), ("x", dtype, (d,))])
    rows["dim"] = d
    rows["x"] = x
    rows.tofile(f)


def normalize(x, enabled):
    if not np.isfinite(x).all():
        raise ValueError("nonfinite source vector")
    if enabled:
        x = np.asarray(x, dtype=np.float64)
        lengths = np.sqrt(np.einsum("ij,ij->i", x, x))
        if np.any(lengths == 0):
            raise ValueError("unit normalization is undefined for a zero vector")
        x = x / lengths[:, None]
    result = np.ascontiguousarray(x, dtype="<f4")
    if not np.isfinite(result).all():
        raise ValueError("vector cannot be represented as finite float32")
    return result


def exact(x, queries, threads=1, block=16384):
    from scipy.spatial.distance import cdist
    from concurrent.futures import ThreadPoolExecutor

    if len(x) < 10 or threads < 1:
        raise ValueError("invalid exact truth configuration")

    # Direct FP64 difference avoids cancellation near the threshold. Sort ties by canonical ID.
    def panel(pair):
        lo, hi = pair
        q = np.asarray(queries[lo:hi], dtype=np.float64)
        ids = np.empty((len(q), 0), dtype="<u4")
        dist = np.empty((len(q), 0), dtype=np.float64)
        for start in range(0, len(x), block):
            scores = cdist(q, np.asarray(x[start : start + block], dtype=np.float64), "sqeuclidean")
            k = min(10, scores.shape[1])
            positions = np.argpartition(scores, k - 1, axis=1)[:, :k]
            local_ids = np.empty((len(q), k), dtype="<u4")
            for i, row in enumerate(scores):
                threshold = np.max(row[positions[i]])
                below = np.flatnonzero(row < threshold)
                ties = np.flatnonzero(row == threshold)[: k - len(below)]
                local_ids[i] = np.concatenate((below, ties))
            dist = np.concatenate((dist, np.take_along_axis(scores, local_ids, axis=1)), axis=1)
            ids = np.concatenate((ids, local_ids + start), axis=1)
            keep = np.lexsort((ids, dist), axis=1)[:, :10]
            ids = np.take_along_axis(ids, keep, axis=1)
            dist = np.take_along_axis(dist, keep, axis=1)
        return ids, dist

    chunks = [(i, min(i + 16, len(queries))) for i in range(0, len(queries), 16)]
    with ThreadPoolExecutor(max_workers=threads) as pool:
        results = list(pool.map(panel, chunks))
    return tuple(np.concatenate(a, axis=0) for a in zip(*results))


def prepare(
    out,
    case,
    base_path,
    query_path,
    threads,
    smoke=False,
    limit=None,
    q_limit=None,
    revision=None,
    official_gt=None,
):
    protocol = definition(case.dataset)
    if not smoke and (case.n, case.dim) != (protocol["n"], protocol["dim"]):
        raise ValueError("case size or dimension does not match published definition")
    n = limit if smoke else case.n
    qn = q_limit if smoke else protocol["queries"]
    if n is None or qn is None or n < 10 or qn < 1:
        raise ValueError("invalid panel shape")
    bp = Path(base_path).resolve()
    qp = Path(query_path).resolve() if query_path else bp
    x = source(bp, "train")
    image = case.dataset == "IMAGE10M"
    separate_split = bp != qp or (bp.suffix in (".h5", ".hdf5") and not image)
    q = source(qp, "test") if separate_split else x
    qstart = 0 if separate_split else n
    if image and separate_split:
        raise ValueError("IMAGE needs one source with disjoint base and reserved row IDs")
    if not image and not separate_split:
        raise ValueError("independent query source required")
    if (
        len(x) < n
        or len(q) < qstart + qn
        or x.shape[1] != q.shape[1]
        or not smoke
        and x.shape[1] != case.dim
    ):
        raise ValueError(
            "source cannot supply the requested dimension, base and disjoint query panel"
        )
    if case.dataset == "MARCO10M" and revision != MARCO_REV:
        raise ValueError("use the approved MARCO release revision")
    d = x.shape[1]
    normalized = protocol["normalization"] == "unit_l2_fp64_then_fp32"
    source_hash = digest(bp)
    query_hash = source_hash if qp == bp else digest(qp)
    receipt = None
    if not smoke:
        if query_hash != protocol["query_hash"] or (
            protocol["base_hash"] and source_hash != protocol["base_hash"]
        ):
            raise ValueError(
                "input bytes do not match the declared publisher version and row selection"
            )
        if protocol["base_hash"] is None:
            receipt = json.loads((bp.parent / "sources.json").read_text())
            check_prefix(receipt, protocol, bp.name, source_hash)
        if protocol["gt_kind"] == "bigann_ids" and official_gt is None:
            sibling = bp.parent / "official.gt"
            if sibling.is_file():
                official_gt = sibling
    if smoke and official_gt is not None:
        raise ValueError("publisher GT cannot be used with synthetic or truncated smoke inputs")
    with fresh(out) as p:
        with (p / "base.fbin").open("wb") as fb, (p / "base.fvecs").open("wb") as fv:
            fb.write(struct.pack("<II", n, d))
            for lo in range(0, n, 8192):
                batch = normalize(x[lo : min(n, lo + 8192)], normalized)
                batch.tofile(fb)
                vecs(fv, batch)
        queries = normalize(q[qstart : qstart + qn], normalized)
        with (p / "queries.fvecs").open("wb") as f:
            vecs(f, queries)
        mapped = source(p / "base.fbin")
        ids, dist, gt_info = ground_truth(
            mapped, queries, protocol, bp, official_gt, threads, smoke, exact, digest
        )
        with (p / "truth.ivecs").open("wb") as f:
            vecs(f, ids, "<u4")
        ids.astype("<u4").tofile(p / "truth.u32")
        np.save(p / "truth-distance2.npy", dist)
        np.arange(n, dtype="<u4").tofile(p / "canonical.u32")
        np.arange(qstart, qstart + qn, dtype="<u8").tofile(p / "query-source-ids.u64")
        # HNSW P(level>=l)=32^-l; floor(log(U)/log(1/32)). Same canonical ID on all layouts.
        rng = np.random.default_rng(20261110)
        with (p / "levels.u8").open("wb") as f:
            for lo in range(0, n, 1 << 20):
                np.floor(-np.log1p(-rng.random(min(n - lo, 1 << 20))) / np.log(32)).astype(
                    "u1"
                ).tofile(f)
        heights = np.memmap(p / "levels.u8", "u1", mode="r")
        files = {f.name: digest(f) for f in p.iterdir()}
        manifest = dict(
            dataset=case.dataset,
            n=n,
            dim=d,
            queries=qn,
            smoke=smoke,
            entry=min(7, n - 1),
            full_entry=int(np.argmax(heights)),
            sha256=files,
            metric="normalized squared L2" if normalized else "squared L2",
            dataset_protocol=protocol,
            protocol_key=cache_key(case.dataset),
            preparation_sha256=preparation_version(),
            publisher_receipt=receipt,
            preprocessing=dict(
                base=protocol["normalization"],
                query=protocol["normalization"],
                centered=False,
                output_dtype="float32",
                source_base_dtype=str(x.dtype),
                source_query_dtype=str(q.dtype),
            ),
            publisher_urls=protocol["source"],
            ground_truth_details=gt_info,
            base_source=bp.name,
            base_source_sha256=source_hash,
            query_source=qp.name,
            query_source_sha256=query_hash,
            source_revision=protocol["revision"],
            base_rows=[0, n],
            query_rows=[qstart, qstart + qn],
            separate_query_split=separate_split,
            gt=gt_info["method"] + " with canonical ID tie order",
            level_seed=20261110,
        )
        manifest["content_key"] = panel_content_key(manifest)
        write_json(p / "manifest.json", manifest)


def sizes(n, case):
    k = case.shards
    if case.ratio == "max=80%":
        big = 4 * n // 5
        rest = n - big
        return [big] + [rest // (k - 1) + (i < rest % (k - 1)) for i in range(k - 1)]
    if ":" in case.ratio:
        a, b = map(int, case.ratio.split(":"))
        cut = n * a // (a + b)
        return [cut, n - cut]
    return [n // k + (i < n % k) for i in range(k)]


def balanced(x, quotas):
    from sklearn.cluster import KMeans

    rng = np.random.default_rng(20261123)
    sample = np.sort(rng.choice(len(x), min(len(x), 65536), replace=False))
    centers = (
        KMeans(len(quotas), n_init=1, max_iter=40, random_state=20261123)
        .fit(x[sample])
        .cluster_centers_.astype("d")
    )
    # Assign by descending preference for the best center, respecting exact quotas.
    from scipy.spatial.distance import cdist

    priority = np.empty(len(x), dtype="<f8")
    for lo in range(0, len(x), 8192):
        scores = cdist(x[lo : lo + 8192], centers, "sqeuclidean")
        best = np.partition(scores, 1, axis=1)[:, :2]
        priority[lo : lo + len(scores)] = best[:, 0] - best[:, 1]
    order = np.argsort(priority, kind="stable")
    left = quotas.copy()
    owner = np.empty(len(x), dtype="<u2")
    for lo in range(0, len(x), 8192):
        ids = order[lo : lo + 8192]
        rank = np.argsort(cdist(x[ids], centers, "sqeuclidean"), axis=1, kind="stable")
        for u, preferences in zip(ids, rank):
            g = next(v for v in preferences if left[v])
            owner[u] = g
            left[g] -= 1
    if any(left):
        raise RuntimeError("balanced cluster quotas not met")
    return np.argsort(owner, kind="stable").astype("<u4")


def layout(out, canonical, case):
    p = Path(canonical)
    m = json.loads((p / "manifest.json").read_text())
    check_panel(m, case.dataset)
    x = source(p / "base.fbin")
    if m["dataset"] != case.dataset or (
        not m["smoke"] and (len(x), x.shape[1]) != (case.n, case.dim)
    ):
        raise ValueError("incompatible canonical inputs")
    cuts = sizes(len(x), case)
    if min(cuts) < 1:
        raise ValueError("empty shard")
    order = (
        balanced(x, cuts)
        if case.partition == "Clustered"
        else np.random.default_rng(case.seed).permutation(len(x)).astype("<u4")
    )
    inverse = np.empty(len(x), dtype="<u4")
    inverse[order] = np.arange(len(x), dtype="<u4")
    truth = source(p / "truth.ivecs")
    with fresh(out) as dst:
        order.tofile(dst / "original.u32")
        inverse.tofile(dst / "inverse.u32")
        np.memmap(p / "levels.u8", "u1", mode="r")[order].tofile(dst / "levels.u8")
        with (dst / "base.fbin").open("wb") as fb, (dst / "base.fvecs").open("wb") as fv:
            fb.write(struct.pack("<II", len(x), x.shape[1]))
            for lo in range(0, len(x), 8192):
                z = x[order[lo : lo + 8192]]
                z.tofile(fb)
                vecs(fv, z)
        (dst / "queries.fvecs").hardlink_to(p / "queries.fvecs")
        with (dst / "truth.ivecs").open("wb") as f:
            vecs(f, inverse[truth], "<u4")
        (dst / "sizes.txt").write_text(" ".join(map(str, cuts)) + "\n")
        result = dict(
            dataset=case.dataset,
            n=m["n"],
            dim=m["dim"],
            sizes=cuts,
            partition=case.partition,
            seed=case.seed,
            cluster_seed=20261123 if case.partition == "Clustered" else None,
            entry=int(inverse[m["entry"]]),
            full_entry=int(inverse[m["full_entry"]]),
            canonical=digest(p / "manifest.json"),
            content_key=m["content_key"],
            protocol_key=cache_key(case.dataset),
            smoke=m["smoke"],
            queries=m["queries"],
        )
        result["sha256"] = {f.name: digest(f) for f in dst.iterdir()}
        write_json(dst / "manifest.json", result)
