"""Summarize three builds, retaining raw sweeps and missing recall brackets."""
import csv
import json
from .work import diagnostic_rows
from statistics import median

from .plan import TARGETS, load_plan
from .results import score


def complete(values):
    v = list(values)
    return median(v) if len(v) == 3 and None not in v else None


def save(path, data):
    columns = dict.fromkeys(k for row in data for k in row)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(data)


def probes(folder, run):
    output = []
    for name in ("coverage", "holdout"):
        path = folder / (name + ".tsv")
        if not path.exists():
            continue
        with path.open() as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        if name == "coverage":
            n = sum(int(r["k"]) for r in rows)
            if not n or len(rows) != len({r["u"] for r in rows}):
                raise ValueError("invalid coverage sample")
            rates = {k: sum(int(r[k]) for r in rows) / n
                     for k in ("seed", "offer", "union", "pool", "adj")}
            output.append(dict(run=run, type=name, total=n, **rates))
        else:
            for b in sorted({int(r["budget"]) for r in rows}):
                folds = [r for r in rows if int(r["budget"]) == b]
                if sorted(r["train_side"] for r in folds) != ["0", "1"]:
                    raise ValueError("incomplete holdout")
                n = sum(int(r["test"]) for r in folds)
                rates = {k: sum(float(r[k]) for r in folds) / n if n else None
                         for k in ("graph", "geo", "both", "random")}
                output.append(dict(run=run, type=name, total=n, budget=b, **rates))
    return output


def summarize(root):
    metrics = ["seconds", "peak_rss_gib", "device_gib", *[f"q{round(t*100)}" for t in TARGETS]]
    medians, curves, phases, builds, pairs, coverage, observations = [], [], [], [], [], [], []
    valid = {}
    for c in load_plan().values():
        recs, rows = [], []
        for rep in (1, 2, 3):
            folder = root / "runs" / c.run_id(rep)
            if not folder.exists():
                continue
            record = json.loads((folder / "record.json").read_text())
            if (record["status"] != "Success" or record["diagnostic"] or
                    record["case"] != c.id or record["repeat"] != rep):
                raise ValueError(f"check incomplete or incompatible run in {folder}")
            targets = score(record["queries"], c.budgets)
            case = {"case": c.id, "smoke": record["smoke"]}
            run = dict(**case, run=record["run_id"], rep=rep)
            row = dict(**run, host=record["host"], seconds=record["core_seconds"],
                       peak_rss_gib=record["peak_rss_kib"] / 2**20,
                       device_gib=(record["peak_device_bytes"] / 2**30
                                   if record.get("peak_device_bytes") else None),
                       **{f"q{round(t*100)}": targets[str(t)]["median"] for t in TARGETS})
            observations.extend({**run, **x} for x in record["queries"])
            builds.append(row)
            recs.append(record)
            rows.append(row)
            profile = folder / "diagnostic/profile.json"
            counts = {}
            if profile.is_file():
                d = json.loads(profile.read_text())["diagnostic"]
                if d["output_sha256"] != record["output_sha256"]:
                    raise ValueError("diagnostic graph mismatch")
                counts = d["phases"]
                coverage.extend(probes(folder, record["run_id"]))
            for stage in record["phases"]:
                phases.append({**run, **stage, **counts.get(stage["stage"], {})})
        if not recs:
            continue
        if len(recs) != 3:
            print(f"{c.id} has {len(recs)} builds. No median reported.")
            continue
        for k in ("smoke", "commit", "input_sha256", "canonical_sha256", "case_settings"):
            if any(r[k] != recs[0][k] for r in recs):
                raise ValueError(f"{c.id} differs in {k}")
        valid[c.id] = (c, recs, rows)
        medians.append({**case, **{k: complete(r[k] for r in rows) for k in metrics}})
        for b in c.budgets:
            def value(key):
                return complete(complete(q[key] for q in r["queries"] if q["budget"] == b)
                                for r in recs)
            curves.append(dict(**case, budget=b, recall=value("recall"), qps=value("qps")))

    # Pair only runs on the same socket with the same query panel and build allocation.
    for a, runs, ar in valid.values():
        if a.method != "PGIM-multi":
            continue
        for b, refs, br in valid.values():
            if (a.partner != b.id or a.variant != "Full / Default"
                    or a.shards != b.shards or a.partition != b.partition
                    or a.ratio != b.ratio):
                continue
            if (b.method != "PiPNN" or b.variant != "Full / Default" or
                    (a.dataset, a.graph, a.cores) != (b.dataset, b.graph, b.cores)):
                continue
            for u, v, x, y in zip(runs, refs, ar, br):
                if (any(u[k] != v[k] for k in ("host", "canonical_sha256", "commit", "smoke"))
                        or u["processes"]["build"]["cores"] != v["processes"]["build"]["cores"]):
                    continue
                pairs.append(dict(run=x["run"], reference=y["run"], smoke=x["smoke"],
                                  speedup=y["seconds"]/x["seconds"],
                                  memory_saved=1-x["peak_rss_gib"]/y["peak_rss_gib"],
                                  **{"relative_"+k: x[k]/y[k] if x[k] and y[k] else None
                                     for k in metrics[3:]}))
    work, diagnostic = [], []
    for row, stages in diagnostic_rows(root):
        work.append(row)
        diagnostic.extend(stages)
    if not builds and not work:
        raise ValueError("no runs")
    out = root / "summary"
    out.mkdir(exist_ok=True)
    for name, data in (("builds", builds), ("medians", medians), ("curves", curves),
                       ("sweeps", observations), ("phases", phases), ("pairs", pairs),
                       ("probes", coverage), ("work", work), ("diagnostics", diagnostic)):
        save(out / (name + ".csv"), data)
    print(f"{len(builds)} builds, {len(medians)} complete configurations in {out}")
