#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Subject-level paired statistics: HyFR vs PnPFlow.

Each .npy volume produced by scripts/reconstruct.py is one subject.  Slices are
averaged inside a subject first, then a paired t 95 % CI and a two-sided
Wilcoxon signed-rank test are computed over subjects.  Slices are never used as
independent samples (they are repeated measures of the same subject).

Usage
-----
    python scripts/evaluate.py --roots out/brainweb_1e4 out/brainweb_3e4 \
                               out/brainweb_5e4 --outdir out/stats
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hyfr.metrics import volume_metrics

METRICS = ("psnr", "ssim", "nrmse")


def subject_rows(root):
    """[(subject, mean metrics of each arm, paired deltas)]"""
    case_map = os.path.join(root, "_case_map.json")
    subjects = {}
    if os.path.exists(case_map):
        for rec in json.load(open(case_map))["cases"]:
            subjects[rec["case"]] = rec.get("subject", rec.get("name", rec["case"]))

    rows = []
    for path in sorted(glob.glob(os.path.join(root, "ref", "*.npy"))):
        tag = os.path.splitext(os.path.basename(path))[0]
        ref = np.load(path)
        arms = {}
        for arm in ("hyfr", "pnpflow"):
            recon = np.load(os.path.join(root, arm, f"{tag}.npy"))
            if recon.shape != ref.shape:
                raise ValueError(f"{tag}: {arm} shape {recon.shape} != ref {ref.shape}")
            arms[arm] = volume_metrics(ref, recon)
        row = dict(subject=subjects.get(tag, tag), n_slices=ref.shape[0])
        for metric in METRICS:
            for arm in ("hyfr", "pnpflow"):
                row[f"{metric}_{arm}"] = arms[arm][metric]
            row[f"d_{metric}"] = arms["hyfr"][metric] - arms["pnpflow"][metric]
        rows.append(row)
    return rows


def summarise(rows, metric):
    delta = np.array([r[f"d_{metric}"] for r in rows])
    n = len(delta)
    worse = metric in ("nrmse",)
    wins = int((delta > 0).sum()) if not worse else int((delta < 0).sum())
    if n < 2:
        return dict(n=n, mean=float(delta.mean()), ci_lo=float("nan"),
                    ci_hi=float("nan"), p=float("nan"), wins=wins)
    half = stats.t.ppf(0.975, n - 1) * delta.std(ddof=1) / np.sqrt(n)
    p = 1.0 if np.allclose(delta, 0) else float(stats.wilcoxon(delta, method="exact").pvalue)
    return dict(n=n, mean=float(delta.mean()), ci_lo=float(delta.mean() - half),
                ci_hi=float(delta.mean() + half), p=p, wins=wins)


def main():
    ap = argparse.ArgumentParser(description="subject-level paired statistics")
    ap.add_argument("--roots", nargs="+", required=True,
                    help="output directories of scripts/reconstruct.py")
    ap.add_argument("--outdir", default=None, help="where to write the CSV files")
    args = ap.parse_args()

    all_rows, table = [], []
    for root in args.roots:
        label = os.path.basename(os.path.normpath(root))
        rows = subject_rows(root)
        if not rows:
            print(f"[skip] {root}: no reconstructions")
            continue
        for r in rows:
            all_rows.append(dict(run=label, **r))
        cells = []
        for metric in METRICS:
            s = summarise(rows, metric)
            if s["n"] < 2:
                cells.append(f"{s['mean']:+.5f} (n=1, descriptive)")
            else:
                cells.append(f"{s['mean']:+.5f} [{s['ci_lo']:+.5f}, {s['ci_hi']:+.5f}] "
                             f"p={s['p']:.4f} {s['wins']}/{s['n']}")
            table.append(dict(run=label, metric=metric, **s))
        print(f"{label} (n={len(rows)}): " + " | ".join(cells))

    if args.outdir:
        os.makedirs(args.outdir, exist_ok=True)
        keys = ["run", "subject", "n_slices"] + \
               [f"{m}_{a}" for m in METRICS for a in ("hyfr", "pnpflow")] + \
               [f"d_{m}" for m in METRICS]
        with open(os.path.join(args.outdir, "subject_level_pairs.csv"), "w",
                  newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(all_rows)
        with open(os.path.join(args.outdir, "subject_level_summary.csv"), "w",
                  newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["run", "metric", "n", "mean", "ci_lo", "ci_hi",
                               "p", "wins"])
            writer.writeheader()
            writer.writerows(table)
        print(f"[saved] {args.outdir}/subject_level_pairs.csv, "
              f"subject_level_summary.csv")


if __name__ == "__main__":
    main()