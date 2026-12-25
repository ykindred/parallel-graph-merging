"""Public sources and format conversion for the benchmark datasets."""

import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import struct
import urllib.request
import numpy as np
from .data import digest, fresh, MARCO_REV, write_json

from .protocol import IMAGE, MARCO, definition


def get(url, path, end=None, expected_etag=None):
    if url.startswith("https://huggingface.co/"):
        url = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip(
            "/"
        ) + url.removeprefix("https://huggingface.co")
    headers = {} if end is None else {"Range": f"bytes=0-{end-1}"}
    with urllib.request.urlopen(
        urllib.request.Request(url, headers=headers), timeout=90
    ) as resp, path.open("xb") as out:
        etag = resp.headers.get("ETag", "").strip('"')
        if expected_etag and etag != expected_etag:
            raise ValueError("publisher object version changed")
        if end is not None:
            if resp.status != 206 or not resp.headers.get("Content-Range", "").startswith(
                f"bytes 0-{end-1}/"
            ):
                raise ValueError("server did not honor the exact byte range")
        shutil.copyfileobj(resp, out, 8 << 20)
    if end is not None and path.stat().st_size != end:
        raise ValueError("incomplete download")
    return etag


def fetch(name, out):
    with fresh(out) as dst:
        urls = []
        receipt = {}
        if name.startswith("DEEP") or name == "SIFT10M":
            spec = definition(name)
            n, d = spec["n"], spec["dim"]
            deep = name.startswith("DEEP")
            item, suffix = (4, ".fbin") if deep else (1, ".u8bin")
            urls = list(spec["source"])
            base = dst / ("base" + suffix)
            standalone = name == "DEEP10M"
            end = None if standalone else 8 + n * d * item
            etag = get(urls[0], base, end, spec["revision"] if deep else None)
            if end is not None:
                if not deep and digest(base) != spec["publisher_prefix_hash"]:
                    raise ValueError("BIGANN publisher prefix digest mismatch")
                with base.open("r+b") as stream:
                    orig, dim = struct.unpack("<II", stream.read(8))
                    if orig != 1000000000 or dim != d:
                        raise ValueError("unexpected publisher header")
                    stream.seek(0)
                    stream.write(struct.pack("<II", n, d))
                receipt.update(etag=etag, byte_range=[0, end])
            if spec["base_hash"] and digest(base) != spec["base_hash"]:
                raise ValueError("unexpected published base bytes")
            queries = dst / ("queries" + suffix)
            get(urls[1], queries)
            if digest(queries) != spec["query_hash"]:
                raise ValueError("incorrect public query bytes")
            if spec["gt_kind"] == "bigann_ids":
                get(spec["gt_source"], dst / "official.gt")
                if digest(dst / "official.gt") != spec["gt_hash"]:
                    raise ValueError("official truth checksum mismatch")
                urls.append(spec["gt_source"])
        elif name == "GloVe1.18M":
            urls = definition(name)["source"]
            get(urls[0], dst / "glove.hdf5")
            if digest(dst / "glove.hdf5") != definition(name)["base_hash"]:
                raise ValueError("unexpected GloVe HDF5 fingerprint")
        elif name == "IMAGE10M":
            urls = [IMAGE]
            get(IMAGE, dst / "imagenet.npy")
            if digest(dst / "imagenet.npy") != definition(name)["base_hash"]:
                raise ValueError("IMAGE LFS SHA-256 mismatch")
            x = np.load(dst / "imagenet.npy", mmap_mode="r")
            if x.shape[0] < 10010000 or x.shape[1] != 768:
                raise ValueError("insufficient independent IMAGE rows")
        elif name == "MARCO10M":
            parts = json.loads(Path(__file__).with_name("marco10m-parts.json").read_text())
            paths = [(path, sha) for path, sha, _ in parts]
            receipt.update(parts=parts, revision=MARCO_REV, rows=10000000)
            matrix = np.lib.format.open_memmap(
                dst / "passages.npy", mode="w+", dtype="<f2", shape=(definition(name)["n"],1024)
            )
            seen = 0
            for path, checksum in paths:
                url = MARCO + path
                urls.append(url)
                shard = dst / Path(path).name
                get(url, shard)
                if digest(shard) != checksum:
                    raise ValueError("MARCO LFS SHA-256 mismatch")
                x = np.load(shard, mmap_mode="r")
                if len(x) != dict((p,n) for p,_,n in parts)[path]:
                    raise ValueError("publisher shard row count differs")
                size = min(len(x), len(matrix) - seen)
                if x.ndim != 2 or x.shape[1] != 1024 or x.dtype != np.dtype("<f2"):
                    raise ValueError("unexpected MARCO embedding shape")
                matrix[seen : seen + size] = x[:size]
                seen += size
                del x
                shard.unlink()
                if seen == len(matrix):
                    break
            if seen != len(matrix):
                raise ValueError("insufficient passage rows")
            matrix.flush()
            del matrix
            url = MARCO + "queries_jsonl/queries.jsonl.gz"
            urls.append(url)
            get(url, dst / "queries.jsonl.gz")
            if (
                digest(dst / "queries.jsonl.gz")
                != definition(name)["publisher_hashes"]["queries_jsonl/queries.jsonl.gz"]
            ):
                raise ValueError("MARCO query LFS SHA-256 mismatch")
            with gzip.open(dst / "queries.jsonl.gz", "rt") as f:
                query = np.asarray([json.loads(next(f))["emb"] for _ in range(1024)], dtype="<f8")
            np.save(dst / "queries.npy", query)
        else:
            raise ValueError("unknown dataset")
        write_json(
            dst / "sources.json",
            {
                "dataset": name,
                **receipt,
                "urls": urls,
                "sha256": {p.name: digest(p) for p in dst.iterdir()},
            },
        )
