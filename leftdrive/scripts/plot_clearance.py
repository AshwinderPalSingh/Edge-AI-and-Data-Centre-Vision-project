#!/usr/bin/env python3
"""Plot comparable points of the two held-out clearance studies."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


METHODS = {
    "legacy": ("Existing bypass", "#475569", "--"),
    "region_baseline": ("Calibrated single frame", "#bf4c11", "-."),
    "temporal": ("Motion-projected history", "#1b5ea8", "-"),
    "temporal_fixed_position": ("Fixed-position history", "#117257", ":"),
}


def plot(paths, output):
    figure, axes = plt.subplots(1,2,figsize=(9.4,3.8),sharex=True,sharey=True,layout="constrained")
    for axis,path,title in zip(axes,paths,("Initial holdout", "Independent replication")):
        run=json.loads(path.read_text())
        for method,(label,color,line) in METHODS.items():
            curve=run["test"]["method_curve"][method]
            points=[(100*item["coverage"],100*item["risk"]) for item in curve.values() if item["at_target"]]
            axis.plot(*zip(*points),label=label,color=color,linestyle=line,marker="o",markersize=3)
        axis.axvline(100*run["primary_coverage"],color="#94a3b8",linewidth=.8)
        axis.set(title=title,xlabel="Pass approval coverage (%)")
        axis.grid(alpha=.22)
    axes[0].set_ylabel("False clearances among approvals (%)")
    figure.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=2,frameon=False)
    figure.savefig(output,dpi=180)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial",type=Path)
    parser.add_argument("replication",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    plot((args.initial,args.replication),args.output)
