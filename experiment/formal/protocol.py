"""Dataset definitions shared by download, preparation, graph construction and collection."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path

BIG = "https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/"
YANDEX = "https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP/"
IMAGE_REV = "ac124cd7feaa298ffe8151d196ffecd391b53474"
MARCO_REV = "e78737fe92ac1b783211b705c12207ca75fcc9b7"
IMAGE = f"https://huggingface.co/datasets/kinianlo/imagenet_embeddings/resolve/{IMAGE_REV}/imagenet_ViT_L_14.npy"
MARCO = (
    f"https://huggingface.co/datasets/CohereLabs/msmarco-v2.1-embed-english-v3/resolve/{MARCO_REV}/"
)
GLOVE = "https://ann-benchmarks.com/glove-100-angular.hdf5"
DEEP_ETAG = "ed22edcea08640670973dde650b852b9-5723"
DEEP_SIZES = {
    "DEEP100K": 100000,
    "DEEP1M": 1000000,
    "DEEP5M": 5000000,
    "DEEP10M": 10000000,
    "DEEP10M-prefix": 10000000,
    "DEEP50M": 50000000,
    "DEEP100M": 100000000,
}


def definition(name):
    common = dict(
        dataset=name,
        schema=2,
        effective_metric="squared_l2",
        coordinates="float32",
        center=False,
        top_k=10,
        tie_order="distance_then_canonical_id",
        query_order="publisher_order",
    )
    if name == "GloVe1.18M":
        checksum = "544af1d5e84e112cd4749571dcfd8ca109818a572f850af75a3a09e093a953c4"
        return dict(
            common,
            n=1183514,
            dim=100,
            queries=1024,
            original_metric="angular",
            normalization="unit_l2_fp64_then_fp32",
            source=[GLOVE],
            revision=checksum,
            selection="HDF5 train, first test rows",
            base_hash=checksum,
            query_hash=checksum,
            gt_kind="hdf5_neighbors",
            gt_source=GLOVE,
        )
    if name == "SIFT10M":
        return dict(
            common,
            n=10000000,
            dim=128,
            queries=1024,
            original_metric="euclidean",
            normalization="none",
            source=[BIG + "bigann/base.1B.u8bin", BIG + "bigann/query.public.10K.u8bin"],
            revision="Big ANN NeurIPS 2021 BIGANN",
            selection="first base and public query rows",
            base_hash="3f92342f582ebe3aa50751be105791e11894c4caac5b9d3321999457c56b054d",
            query_hash="eca755831fc9a8004e14886df48b81109a8ed3bfc6b632509c93c0460a30d552",
            publisher_prefix_hash="24f9c72cb7cf4cb388a2e6e2eeb939f671739be16e84edc9b3b52813063c918f",
            gt_kind="bigann_ids",
            gt_source=BIG + "GT_10M/bigann-10M",
            gt_hash="80a4e35d5dc918e00e55f81e133e333e3b65f4de1426728c8a3ca93ac5ce74df",
        )
    if name in DEEP_SIZES:
        standalone = name == "DEEP10M"
        result = dict(
            common,
            n=DEEP_SIZES[name],
            dim=96,
            queries=4096,
            original_metric="euclidean",
            normalization="none",
            source=[
                YANDEX + ("base.10M.fbin" if standalone else "base.1B.fbin"),
                YANDEX + "query.public.10K.fbin",
            ],
            revision="dfefc55170807d8dfcc5e7c1a415ce16-458" if standalone else DEEP_ETAG,
            selection=(
                "standalone 10M in publisher order"
                if standalone
                else "fixed 1B prefix in publisher order"
            ),
            base_hash=(
                "290b341abc7ba570541e013fd20fd6d38c5873490ef395b512de5ed8dee18ce7"
                if standalone
                else None
            ),
            query_hash="8438fc763f14e0f9741fda15b3e11215aef089ce17d1ad47d53b52a7c9fda5bb",
            gt_kind="exhaustive",
            gt_source=None,
        )
        if name == "DEEP10M-prefix":
            result.update(gt_kind="bigann_ids", gt_source=BIG + "GT_10M/deep-10M",
                          gt_hash="1143a372b9fb64170aa032e084d1659d9c090c57601f0aefdb3e2c2f79f51369")
        if name == "DEEP100M":
            result.update(
                gt_kind="bigann_ids",
                gt_source=BIG + "GT_100M/deep-100M",
                gt_hash="766d7e0e2ff81796f44adfc46e2cab98809c8e802b952063d7b8fa647697066f",
            )
        return result
    if name == "IMAGE10M":
        checksum = "a9679501568b40d054e8918902d5b20285935d3bd54195c9878aa8894c626601"
        return dict(
            common,
            n=10000000,
            dim=768,
            queries=10000,
            original_metric="unspecified_by_embedding_release",
            normalization="none",
            source=[IMAGE],
            revision=IMAGE_REV,
            selection="base [0,10000000), query [10000000,10010000)",
            base_hash=checksum,
            query_hash=checksum,
            gt_kind="exhaustive",
            gt_source=None,
        )
    if name == "MARCO10M":
        shards = json.loads(Path(__file__).with_name("marco10m-parts.json").read_text())
        parts = [(path, sha) for path, sha, _ in shards]
        q = "queries_jsonl/queries.jsonl.gz"
        return dict(
            common,
            n=10000000,
            dim=1024,
            queries=1024,
            original_metric="cosine",
            normalization="unit_l2_fp64_then_fp32",
            source=[MARCO + p for p, _ in parts] + [MARCO + q],
            publisher_hashes={
                **dict(parts),
                q: "78e4ea8df0ff355f5169bffc96a7828b4fdb2392eada0b11345ff2a118739d8d",
            },
            revision=MARCO_REV,
            selection="first 10M passage offsets in shard order, first 1024 public queries",
            base_hash=None,
            query_hash="5ae2bf2da98f99ad0f9bfbc7fb721060c5fce67ee0aa64c3ce1772db00f6621b",
            gt_kind="exhaustive",
            gt_source=MARCO + q,
        )
    raise ValueError(f"no formal dataset protocol for {name}")


@lru_cache(maxsize=1)
def preparation_version():
    h = hashlib.sha256()
    for name in ("protocol.py", "data.py", "datasets.py", "official_truth.py"):
        h.update(name.encode() + b"\0" + Path(__file__).with_name(name).read_bytes())
    return h.hexdigest()


@lru_cache(maxsize=None)
def cache_key(dataset):
    payload = dict(protocol=definition(dataset), preparation_sha256=preparation_version())
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def cache_name(dataset):
    return dataset + "--" + cache_key(dataset)


def panel_content_key(manifest):
    """Bind the cache entry to source bytes, the materialized vectors, IDs and exact truth."""
    files = manifest["sha256"]
    content = dict(
        protocol=manifest["protocol_key"],
        source=[manifest["base_source_sha256"], manifest["query_source_sha256"]],
        splits=[manifest["base_rows"], manifest["query_rows"], manifest["separate_query_split"]],
        truth=manifest["ground_truth_details"],
        smoke=manifest["smoke"],
        artifacts={
            k: files[k]
            for k in (
                "base.fbin",
                "queries.fvecs",
                "canonical.u32",
                "query-source-ids.u64",
                "truth.ivecs",
                "truth-distance2.npy",
            )
        },
    )
    return hashlib.sha256(
        json.dumps(content, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def check_panel(m, dataset):
    spec = definition(dataset)
    if (
        m.get("dataset") != dataset
        or m.get("dataset_protocol") != spec
        or m.get("protocol_key") != cache_key(dataset)
        or m.get("preparation_sha256") != preparation_version()
        or m.get("content_key") != panel_content_key(m)
    ):
        raise ValueError(
            "panel belongs to another data release, preprocessing version or distance protocol"
        )
    if not m.get("smoke"):
        if (m.get("n"), m.get("dim"), m.get("queries")) != (
            spec["n"],
            spec["dim"],
            spec["queries"],
        ):
            raise ValueError("formal panel shape or query count differs from protocol")
        if m.get("query_source_sha256") != spec["query_hash"] or not m.get("base_source_sha256"):
            raise ValueError("source fingerprint differs from dataset protocol")
        if spec["base_hash"] and m["base_source_sha256"] != spec["base_hash"]:
            raise ValueError("base fingerprint differs from dataset protocol")
        if not spec["base_hash"]:
            check_prefix(
                m.get("publisher_receipt", {}), spec, m["base_source"], m["base_source_sha256"]
            )


def check_prefix(receipt, spec, filename, actual_hash):
    if spec["dataset"] == "MARCO10M":
        parts=json.loads((Path(__file__).with_name("marco10m-parts.json")).read_text())
        if (receipt.get("dataset")!="MARCO10M" or receipt.get("parts")!=parts or
            receipt.get("urls")!=spec["source"] or receipt.get("revision")!=MARCO_REV or
            receipt.get("rows")!=spec["n"] or receipt.get("sha256",{}).get(filename)!=actual_hash):
            raise ValueError("MARCO10M requires all six verified publisher shards and an exact 10M prefix")
        return
    size = 8 + spec["n"] * spec["dim"] * 4
    if not (
        receipt.get("dataset") == spec["dataset"]
        and receipt.get("urls", [])[:1] == spec["source"][:1]
        and receipt.get("etag") == spec["revision"]
        and receipt.get("byte_range") == [0, size]
        and receipt.get("sha256", {}).get(filename) == actual_hash
    ):
        raise ValueError("DEEP prefix needs the verified publisher range receipt from fetch")
