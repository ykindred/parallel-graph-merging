"""Map each configuration to one build. Query sweeps always reopen that build's output."""

from dataclasses import dataclass
from pathlib import Path
import math
import sys
from .protocol import cache_name
from .plan import ROOT, CPU_BUDGETS, GPU_BUDGETS

DUAL = {
    "Random Seeds": ["--seed-method", "random"],
    "CrossQuery Seeds": ["--seed-method", "cross-query"],
    "No Fallback-Clustered": ["--fallback", "off"],
    "Full-Clustered": [],
    "No Propagate": ["--rounds", 0],
    "Source-only": ["--target-expansions", 0],
    "Target-only": ["--source-neighbors", 0],
    "No Reverse": ["--nomination", "none"],
    "Cross-only": ["--nomination", "cross"],
    "No Connectivity Repair": ["--connectivity", "off"],
    "alpha_f=1.15": ["--pruning", "relaxed", "--alpha", 1.15],
}
MULTI_ABLATIONS = ['all-centers', 'alpha100', 'alpha110', 'centroid-pool', 'geometry', 'no-correction', 'no-history-reverse', 'no-native', 'no-propagation', 'no-seed-path', 'point-only', 'ports12', 'ports16', 'ports22', 'random', 'rebuild', 'shared-only']
for key, flag, values in [
    ("F", "--forward-capacity", [24, 48]),
    ("H", "--history", [24, 64]),
    ("T", "--rounds", [1, 2, 4, 8]),
    ("L", "--leaf", [64, 256]),
    ("tau", "--trees", [2, 4]),
]:
    DUAL.update({f"{key}={v}": [flag, v] for v in values})
DUAL["T=1"] += ["--source-neighbors", 8, "--target-expansions", 2, "--forward-capacity", 32]
KINDS = {
    "HNSW Layer-0": "l0",
    "Full HNSW": "full",
    "NSG": "nsg",
    "Vamana": "vamana",
    "CAGRA": "cagra",
}


@dataclass
class Job:
    stage: str
    argv: list

    def __post_init__(self):
        self.argv = [str(v) for v in self.argv]


@dataclass
class Paths:
    root: Path
    cpu: Path
    gpu: Path

    def canonical(self, c):
        return self.root / "panels" / cache_name(c.dataset)

    def layout(self, c):
        return (
            self.root
            / "layouts"
            / cache_name(c.dataset)
            / f"{c.partition}-{c.shards}-{c.ratio.replace(':','_')}-s{c.seed}"
        )

    def sources(self, c):
        return self.layout(c) / ("source-" + KINDS[c.graph])

    def result(self, c, rep):
        return self.root / "runs" / c.run_id(rep)


def pipnn_options(kind, variant="Full / Default"):
    fanouts = {"Full / Default": 10, **{f"fanout=({n},3); budget={3*n}": n for n in (2, 3, 5, 10, 15, 25)}}
    first = fanouts[variant]
    return [
        "--leaf-knn", 2, "--alpha", 1.2, "--clusters", 1, "--leaf-capacity", 1024,
        "--first-fanout", first, "--second-fanout", 3, "--fanout-budget", 3 * first,
        "--fanout-per-level", 0, "--top-leaders", 1000, "--leader-fraction", 0.005,
        "--fixed-leaders", 0, "--hash-bits", 12, "--table-size", 160,
        "--leaf-method", "bidirected-eigen", "--prune", "on", "--final-prune", "on",
        "--reservoir", "on", "--level-by-level", "off", "--no-merge", "off",
        "--degree", 32 if kind == "nsg" else 64, "--upper-degree", 32,
    ]


def schedule(c, paths, dest, info, cores=None, query_cores=None, diagnostic=False, budgets=None):
    b = paths.cpu
    folder = paths.canonical(c)
    physical = paths.layout(c)
    sources = paths.sources(c)
    kind = KINDS[c.graph]
    m = c.method
    build = cores or c.cores
    qt = query_cores or (7 if c.platform == "GPU" else 64)
    rebuild = c.task == "Rebuild"
    active = folder if rebuild else physical
    ep = info["full_entry"] if kind == "full" else info["entry"]
    x = active / "base.fbin"
    output = dest / (
        "index.cagra"
        if kind == "cagra"
        else "index.graph" if kind in ("nsg", "vamana") else "index.native"
    )
    shards = [sources / f"source{i}.native" for i in range(c.shards)]
    v = c.variant
    jobs = []

    def add(name, *argv):
        jobs.append(Job(name, list(argv)))

    nondefault = v != "Full / Default"
    if kind == "cagra":
        args = [
            "--base",
            folder / "base.fvecs",
            "--mapping",
            folder / "canonical.u32" if rebuild else physical / "original.u32",
            "--n",
            info["n"],
            "--cut",
            info["n"] // 2 if rebuild else info["sizes"][0],
            "--cache",
            sources,
            "--formal",
            1,
            "--batch",
            256,
            "--host-threads",
            build,
        ]
        build_args = (
            ["--action", "rebuild"]
            if rebuild
            else [
                "--action",
                "run",
                "--method",
                {
                    "PGIM-dual GPU": "PGIM-dual",
                    "CAGRA Fastener": "Fastener",
                }[m],
                "--seed",
                20261110,
                "--queries",
                info["queries"],
                "--validation",
                1,
                "--skip-query",
                1,
            ]
        )
        if m == "CAGRA Fastener":
            build_args += [
                "--levels",
                2,
                "--root_fanout",
                2,
                "--lower_fanout",
                3,
                "--leader_fraction",
                0.02,
                "--max_leaders",
                1024,
                "--leaf_size",
                256,
                "--leaf_degree",
                4,
            ]
        add(
            "build",
            paths.gpu / "ggm_cagra",
            *args,
            *build_args,
            "--output",
            dest / "build.jsonl",
            "--save-graph",
            output,
            "--raw-graph",
            dest / "edges.u32",
        )
        add(
            "query",
            paths.gpu / "ggm_cagra",
            *args,
            "--action",
            "query",
            "--graph",
            output,
            "--query",
            folder / "queries.fvecs",
            "--truth",
            folder / "truth.u32",
            "--queries",
            info["queries"],
            "--budgets",
            ",".join(map(str, budgets or GPU_BUDGETS)),
            "--output",
            dest / "queries.jsonl",
        )
        return jobs
    if m == "PGIM-dual CPU" and kind == "l0":
        flags = DUAL[v] if nondefault else []
        add(
            "build",
            b / "ggm_merge_cpu",
            *shards,
            output,
            "--threads",
            build,
            "--entry",
            ep,
            *flags,
            *(["--audit-topology", 1] if diagnostic else []),
        )
    elif m == "PGIM-multi":
        if kind != "l0" or (nondefault and v not in MULTI_ABLATIONS):
            raise ValueError(f"unsupported frozen multi configuration: {kind} / {v}")
        tool = "ggm_ablate_pgim_multi" if nondefault else "ggm_merge_pgim_multi"
        add("build", b / tool, "--threads", build, "--entry", ep,
            *(["--ablate", v] if nondefault else []), output, *shards)
    elif m == "PiPNN":
        add(
            "build",
            b / "ggm_native",
            "pipnn",
            kind,
            build,
            ep,
            output,
            x,
            folder / "levels.u8" if kind == "full" else "-",
            *pipnn_options(kind, v),
        )
    elif m in ("RNSM", "PGIM-dual CPU") and kind == "full":
        add(
            "build",
            b / "ggm_native",
            "rnsm" if m == "RNSM" else "pgim",
            "full",
            build,
            ep,
            output,
            *shards,
        )
    elif m in ("RNSM", "PGIM-dual CPU") and kind in ("nsg", "vamana"):
        native = [sources / s / "graph" for s in ("a", "b")]
        if m == "RNSM":
            add("build", b / "ggm_native", "rnsm", kind, build, ep, output, x, *native)
        else:
            add(
                "build",
                b / "ggm_flat",
                "merge",
                kind,
                active / "base.fvecs",
                *native,
                output,
                "--threads",
                build,
                "--degree",
                32 if kind == "nsg" else 64,
            )
    elif m == "RNSM":
        limits = {
            "Full / Default": (40, 10),
            **{f"global/local={v}/{v//4}": (v, v//4) for v in (8,20,40,160,320)},
            "global/local=80/20": (80, 20),
        }[v]
        add("build", b / "ggm_rnsm", active, sources, output, "online", build, *limits)
    elif m == "HNSW Rebuild":
        name = {f"efC={k}": f"ggm_layer0_rebuild_{k}" for k in (32,80,400)}.get(v, "ggm_layer0_rebuild")
        add("build", b / name, x, 0, info["n"], 11, build, output)
    elif m == "Incremental Insertion":
        add("build", b / "ggm_layer0_insert", x, shards[1], info["sizes"][0], build, output,
            *([active / "levels.u8", ep] if kind == "full" else []))
    elif m == "HNSW-Merger" and kind in ("nsg", "vamana"):
        add("build", b / "ggm_hnsw_merger_flat", kind, build, active / "base.fvecs",
            sources / "a/graph", sources / "b/graph", output)
    elif m in ("HNSW-Merger", "HNSW-Merger-large-first"):
        mode = ("full" if kind=="full" else "dual") if m == "HNSW-Merger" else "large-first"
        add("build", b / "ggm_hnsw_merger", mode, "--require-uncounted", "--lambda",
            ({"Full / Default": 4, **{f"lambda={v}":v for v in (1,2,4,8,16,32)}}[v] if mode != "large-first" else "adaptive"), build, ep, output, *shards)
    elif m == "FGIM":
        converted = dest / "source-rows"
        result = dest / "reference"
        if c.shards not in (2, 8):
            raise ValueError("FGIM expects two or eight input graphs")
        adapter = "ggm_graphs_eight" if c.shards == 8 else "ggm_graphs"
        add("input-adapter", b / adapter, "sources", active / "base.fvecs", *shards, converted)
        name = {f"L={k}": f"ggm_fgim_{k}" for k in (8,24,128)}.get(v, "ggm_fgim")
        if c.shards == 8:
            name = "ggm_fgim_eight"
        add("build", b / name, physical / "fgim-vectors", converted, result, "--formal")
        add(
            "output-adapter",
            b / adapter,
            "flatten",
            active / "base.fvecs",
            result / "merged.cgraph",
            output,
            ep,
        )
    elif m in ("PGIM-dual+Huffman", "PGIM-dual+Large-first"):
        add("build", b / "ggm_pairwise_cpu", build, output, "--entry", ep,
            *(["--large-first"] if m == "PGIM-dual+Large-first" else []), *shards)
    elif m == "PGIM-dual+MOS":
        add("build", b / "ggm_pgim_mos", build, ep, output, *shards)
    elif m in ("RNSM+MOS", "HNSW-Merger+MOS"):
        opts = []
        if c.partition == "Clustered":
            add(
                "centroids",
                sys.executable,
                ROOT / "experiment/pgim.py",
                "centroids",
                active,
                dest / "centroids.fvecs",
            )
            add(
                "planner",
                sys.executable,
                ROOT / "baselines/mos/plan_mos.py",
                dest / "centroids.fvecs",
                dest / "order.fvecs",
            )
            opts = [
                "--weighted-order",
                dest / "order.fvecs",
                "--max-degree",
                4 * math.ceil(math.sqrt(c.shards)) + 1,
            ]
        if m == "HNSW-Merger+MOS":
            add("build", b / "ggm_hnsw_merger", "mos", "--require-uncounted", "--lambda", 4, *opts, build, ep, output, *shards)
        else:
            add("build", b / "ggm_mos", *opts, info["dim"], build, output, *shards)
    else:
        raise ValueError(f"unimplemented combination {m}/{kind}/{v}")
    budgets = [k for k in (budgets or c.budgets) if k not in c.extensions]
    if kind in ("nsg", "vamana"):
        add("inspect", b / "ggm_flat", "inspect", kind, output)
    else:
        add(
            "inspect",
            b / "ggm_inspect",
            output,
            ep,
            *(["--levels", active / "levels.u8"] if kind == "full" else ["--flat"]),
        )
    for r in range(3):
        grid = budgets[r:] + budgets[:r]
        if kind in ("nsg", "vamana"):
            add(
                f"Q{r+1}",
                b / "ggm_flat",
                "query",
                kind,
                active / "base.fvecs",
                output,
                active / "queries.fvecs",
                active / "truth.ivecs",
                "--threads",
                qt,
                *grid,
            )
        else:
            opts = ["--full"] if kind == "full" else ["--level0-entry", ep]
            add(
                f"Q{r+1}",
                b / "ggm_query",
                output,
                active,
                "--formal",
                *opts,
                "--threads",
                qt,
                *grid,
            )
    # Supplementary ef values were measured in separate processes on the same graph.
    primary = jobs[-3:]
    for budget in c.extensions:
        for query in primary:
            add(f"{query.stage}-extra-{budget}", *query.argv[:-len(budgets)], budget)
    return jobs
