"""Run the paper experiments. All generated files live under --root."""
import argparse
import json
import os
from pathlib import Path
import tempfile

from formal.commands import Paths
from formal.data import layout, prepare, write_json
from formal.datasets import fetch
from formal.execute import centroids, prepare_sources, verify
from formal.plan import ROOT, load_plan
from formal.profile import stage_profile
from formal.protocol import MARCO_REV
from formal.run import binary_record, run_case, verify_measurement_checkout
from formal.summary import summarize


def inputs(dataset, directory):
    if dataset.startswith("DEEP") or dataset.startswith("SIFT"):
        suffix = "fbin" if dataset.startswith("DEEP") else "u8bin"
        return directory / f"base.{suffix}", directory / f"queries.{suffix}"
    if dataset.startswith("MARCO"):
        return directory / "passages.npy", directory / "queries.npy"
    return directory / ("imagenet.npy" if dataset == "IMAGE10M" else "glove.hdf5"), None


def prepare_case(paths, c, args):
    panel = paths.canonical(c)
    workers = 7 if c.platform == "GPU" else 96
    if not panel.exists():
        directory = paths.root / "sources" / c.dataset
        if not args.base and not directory.exists():
            fetch(c.dataset, directory)
        base, query = inputs(c.dataset, directory)
        prepare(panel, c, args.base or base, args.query or query, workers,
                revision=MARCO_REV, official_gt=args.gt)
    elif args.base or args.query or args.gt:
        raise ValueError("choose a new --root for new inputs")
    if c.task != "Rebuild":
        if not paths.layout(c).exists():
            layout(paths.layout(c), panel, c)
        prepare_sources(paths, c, workers, paths.cpu / "nsg_build")


def profile(paths, c, rep, snapshots, smoke=0):
    if c.method != "PGIM-multi":
        raise ValueError("profile requires a PGIM-multi case")
    directory = paths.result(c, rep)
    record = json.loads((directory / "record.json").read_text())
    if record["status"] != "Success" or bool(smoke) != record["smoke"]:
        raise ValueError("profile requires a successful run in the same measurement mode")
    if not smoke:
        verify_measurement_checkout()
        binary_record(paths.cpu / "ggm_profile_pgim_multi", record["commit"], False)
    info = verify(paths.layout(c))
    verify(paths.sources(c))
    os.environ["GGM_COVERAGE"] = str(directory / "coverage.tsv")
    if c.variant == "Full / Default":
        os.environ["GGM_HOLDOUT"] = str(directory / "holdout.tsv")
    try:
        with tempfile.TemporaryDirectory(dir=directory) as scratch:
            stage_profile(paths, c, info, directory, record, Path(scratch), paths.cpu,
                          smoke or c.cores, full_topology=snapshots)
    finally:
        os.environ.pop("GGM_COVERAGE", None)
        os.environ.pop("GGM_HOLDOUT", None)
    out = directory / "diagnostic" / "profile.json"
    write_json(out, {k: record[k] for k in ("diagnostic", "topology_states") if k in record})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "runs")
    parser.add_argument("--build", type=Path, default=ROOT / "build")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("list", help="list configurations")
    sub.add_parser("summarize", help="aggregate completed builds and sweeps")
    internal = sub.add_parser("centroids", help="compute MOS input centers")
    internal.add_argument("directory", type=Path)
    internal.add_argument("output", type=Path)
    cases = load_plan()
    for action in ("prepare", "run", "diagnose", "profile"):
        cmd = sub.add_parser(action)
        cmd.add_argument("cases", nargs="+", metavar="CASE")
        if action == "prepare":
            for flag in ("base", "query", "gt"):
                cmd.add_argument("--" + flag, type=Path)
        else:
            cmd.add_argument("--repeat", type=int, choices=(1, 2, 3),
                             help="run only this repetition (default 1, 2 and 3)")
            if action == "profile":
                cmd.add_argument("--snapshots", action="store_true")
    a = parser.parse_args()
    if a.action == "list":
        for key, c in cases.items():
            print(key, c.method, c.variant, c.cores, sep="\t")
        return
    if a.action == "centroids":
        return centroids(a.directory, a.output)
    root = a.root.resolve()
    if a.action == "summarize":
        return summarize(root)
    if len(set(a.cases)) != len(a.cases) or not set(a.cases) <= cases.keys():
        parser.error("use distinct case names from list")
    root.mkdir(parents=True, exist_ok=True)
    build = a.build.resolve()
    diagnostic = a.action == "diagnose"
    if diagnostic:
        build = build / "diagnostic"
    paths = Paths(root, build / "cpu", build / "gpu")
    os.environ["GGM_PIPNN_LIBRARY"] = str(build / "pip/libggm_pipnn.so")
    if a.action == "prepare":
        if any([a.base, a.query, a.gt]) and len(a.cases) != 1:
            parser.error("prepare custom input once with a single case")
        for key in a.cases:
            prepare_case(paths, cases[key], a)
        return
    for rep in ([a.repeat] if a.repeat else [1, 2, 3]):
        order = []
        for key in a.cases:
            c = cases[key]
            if key in order:
                continue
            if c.partner in a.cases:
                order.extend(sorted([key, c.partner], key=lambda k: cases[k].order[rep-1]))
            else:
                order.append(key)
        for key in order:
            c = cases[key]
            if a.action == "profile":
                result = profile(paths, c, rep, a.snapshots)
            else:
                result = run_case(paths, c, rep, diagnostic="stages" if diagnostic else None)
            print(result, flush=True)


if __name__ == "__main__":
    main()
