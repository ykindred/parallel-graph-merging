import statistics
from .plan import TARGETS


def adjacent(points, target):
    ordered = sorted(points, key=lambda p: p["budget"])
    if len({p["budget"] for p in points}) != len(points):
        raise ValueError("duplicate budget within a sweep")

    def rec(a, b, latency):
        return {
            "qps": 1 / latency,
            "lower_budget": a["budget"],
            "upper_budget": b["budget"],
            "lower_recall": a["recall"],
            "upper_recall": b["recall"],
            "lower_latency": a["seconds"] / a["queries"],
            "upper_latency": b["seconds"] / b["queries"],
        }

    for p in ordered:
        if p["recall"] == target:
            return rec(p, p, p["seconds"] / p["queries"])
    for a, b in zip(ordered, ordered[1:]):
        if a["recall"] < target < b["recall"] or b["recall"] < target < a["recall"]:
            v = (target - a["recall"]) / (b["recall"] - a["recall"])
            return rec(
                a, b, (1 - v) * a["seconds"] / a["queries"] + v * b["seconds"] / b["queries"]
            )
    return {"qps": None}


def score(rows, budgets):
    result = {}
    for r in ("Q1", "Q2", "Q3"):
        p = [x for x in rows if x["sweep"] == r]
        if len(p) != len(budgets) or set(x["budget"] for x in p) != set(budgets):
            raise ValueError("incomplete query sweep " + r)
        if any(
            x["queries"] <= 0
            or x["seconds"] <= 0
            or not 0 <= x["id_hits"] <= x["hits"] <= 10 * x["queries"]
            for x in p
        ):
            raise ValueError("invalid hit count or timing")
        for x in p:
            x["recall"] = x["hits"] / (10 * x["queries"])
            x["qps"] = x["queries"] / x["seconds"]
        for t in TARGETS:
            result.setdefault(str(t), {})[r] = adjacent(p, t)
    for v in result.values():
        a = [s["qps"] for s in v.values()]
        v["median"] = statistics.median(a) if all(x is not None for x in a) else None
    return result
