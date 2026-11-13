"""Plot measured Recall@10-QPS and core build time versus bracketed target QPS."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def plot(run, out):
    if out.exists():
        raise FileExistsError(out)
    curves=read(run/"curves.csv")
    matched=read(run/"matched.csv")
    fig,(left,right)=plt.subplots(1,2,figsize=(10.5,4.3),layout="constrained")
    for name in dict.fromkeys(row["method"] for row in curves):
        rows=sorted((r for r in curves if r["method"]==name),key=lambda r:int(r["ef"]))
        line,=left.plot([float(r["recall"]) for r in rows],[float(r["qps"]) for r in rows],
                        marker=".",label=name)
        cost=json.loads((run/(name+"-build.json")).read_text())["core_seconds"]
        for r in matched:
            if r["method"]==name and r["target"]=="0.95" and r["qps"]:
                right.scatter(cost,float(r["qps"]),color=line.get_color())
                right.annotate(name,(cost,float(r["qps"])),xytext=(4,3),textcoords="offset points",fontsize=8)
    left.set(xlabel="Recall@10",ylabel="Queries / second",yscale="log")
    left.legend(fontsize=8);right.set(xlabel="Core construction (s)",ylabel="Queries / second at Recall@10 = .95")
    for ax in (left,right):ax.grid(alpha=.2)
    fig.savefig(out,dpi=160)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();plot(a.run,a.out)
