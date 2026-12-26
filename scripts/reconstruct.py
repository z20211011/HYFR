#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reconstruct subjects with HyFR and with the PnPFlow baseline.

Both arms share the same simulated acquisition and the same CFM noise sequence,
so every slice-wise difference is a paired comparison.

Output layout (directly consumable by scripts/evaluate.py):

    <out-root>/ref/case00.npy       ground-truth (normal-dose) volume
    <out-root>/hyfr/case00.npy      HyFR reconstruction
    <out-root>/pnpflow/case00.npy   PnPFlow reconstruction
    <out-root>/_case_map.json       case -> subject / slice bookkeeping

Examples
--------
BrainWeb, five phantoms, 1 % dose::

    python scripts/reconstruct.py --data brainweb --dose 1e4 \
        --data-root /data/BrainWeb/ALL_IN_ONE \
        --subjects subject_04 subject_06 subject_20 subject_05 subject_18 \
        --weights weights/otcfm_pet_ct_weights_step_400000.pt \
        --out-root out/brainweb_1e4 --gpu 0

Clinical, 15 patients, 20 central slices each, 5 % dose::

    python scripts/reconstruct.py --data clinical --dose 5e4 \
        --clinical-json /data/train_data_list_normal.json \
        --patients 1:16 --per-case 20 \
        --weights weights/otcfm_pet_ct_weights_step_400000.pt \
        --out-root out/clinical_5e4 --gpu 0
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hyfr import (AdaptiveWeight, HyFRConfig, MomentumState, PnPFlowConfig,
                  build_radon, hyfr_reconstruct, load_prior, poisson_sinogram,
                  pnpflow_reconstruct, sample_initial_noise)
from hyfr.data import BrainWebDataset, LDPETDataset, clinical_patient_ranges

IMAGE_SIZE, N_ANGLES = 200, 180
BASE_SEED = 20261226


def parse_slices(n_items, spec, per_case):
    """Slice offsets inside one subject.

    ``--per-case N`` (paper setting) takes N evenly spaced slices from the
    central 70 % of the volume; ``--slices`` accepts "all" or "lo:hi[:step]".
    """
    if per_case and per_case > 0:
        if per_case >= n_items:
            return list(range(n_items))
        lo, hi = int(round(0.15 * n_items)), int(round(0.85 * n_items)) - 1
        return sorted({int(round(v)) for v in np.linspace(lo, hi, per_case)})
    if spec in (None, "", "all"):
        return list(range(n_items))
    parts = [int(p) for p in spec.split(":")]
    if len(parts) == 2:
        lo, hi, step = parts[0], parts[1], 1
    elif len(parts) == 3:
        lo, hi, step = parts
    else:
        raise ValueError("--slices must be 'all', 'lo:hi' or 'lo:hi:step'")
    return list(range(lo, min(hi, n_items - 1) + 1, step))


def as_dataset(dataset, offsets):
    if len(offsets) == len(dataset):
        return dataset
    return Subset(dataset, offsets)


def build_cases(args):
    """[(subject_name, dataset, slice_indices)]"""
    cases = []
    if args.data == "brainweb":
        for subject in args.subjects:
            _, files = BrainWebDataset.resolve_subject(args.data_root, subject)
            dataset = BrainWebDataset(files, image_size=IMAGE_SIZE)
            offsets = parse_slices(len(files), args.slices, args.per_case)
            indices = [int(os.path.basename(files[o]).split("_")[2].split(".")[0])
                       for o in offsets]
            cases.append((subject, as_dataset(dataset, offsets), indices))
    else:
        ranges = clinical_patient_ranges(args.clinical_json)
        first, last = (int(v) for v in args.patients.split(":"))
        for patient, start, end in ranges[first:last]:
            dataset = LDPETDataset(args.clinical_json, index_range=(start, end + 1),
                                   dose_level=args.dose_level, image_size=IMAGE_SIZE)
            offsets = parse_slices(len(dataset), args.slices, args.per_case)
            cases.append((patient, as_dataset(dataset, offsets),
                          [start + o for o in offsets]))
    return cases


def main():
    ap = argparse.ArgumentParser(description="HyFR / PnPFlow reconstruction")
    ap.add_argument("--data", choices=["brainweb", "clinical"], required=True)
    ap.add_argument("--dose", default="1e4",
                    help="total detected events, e.g. 1e4 (1%%), 3e4 (2.5%%), 5e4 (5%%)")
    ap.add_argument("--weights", required=True, help="CFM prior checkpoint")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--methods", nargs="+", default=["hyfr", "pnpflow"],
                    choices=["hyfr", "pnpflow"])
    ap.add_argument("--steps", type=int, default=100, help="number of iterations N")
    ap.add_argument("--slices", default="all",
                    help="'all', 'lo:hi' or 'lo:hi:step' slice offsets")
    ap.add_argument("--per-case", type=int, default=0,
                    help="evenly spaced slices from the central 70%% (0 = all)")
    ap.add_argument("--seed", type=int, default=BASE_SEED)
    ap.add_argument("--skip-existing", action="store_true")
    # dataset locations
    ap.add_argument("--data-root", default="/data/BrainWeb/ALL_IN_ONE")
    ap.add_argument("--subjects", nargs="+",
                    default=["subject_04", "subject_06", "subject_20"])
    ap.add_argument("--clinical-json", default="/data/train_data_list_normal.json")
    ap.add_argument("--patients", default="1:16", help="patient index range a:b")
    ap.add_argument("--dose_level", default="D4", help="low-dose DICOM series tag")
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    total_count = float(args.dose)
    os.makedirs(args.out_root, exist_ok=True)
    for sub in ("ref", "hyfr", "pnpflow"):
        os.makedirs(os.path.join(args.out_root, sub), exist_ok=True)

    radon = build_radon(IMAGE_SIZE, N_ANGLES)
    prior = load_prior(args.weights, device=device, image_size=IMAGE_SIZE)

    hyfr_cfg = HyFRConfig(image_size=IMAGE_SIZE, num_steps=args.steps,
                          adapt=AdaptiveWeight())
    pnp_cfg = PnPFlowConfig(image_size=IMAGE_SIZE, num_steps=args.steps)

    cases = build_cases(args)
    print(f"[{args.data} dose={total_count:g}] {len(cases)} subjects, device={device}")
    meta = []

    with torch.no_grad():
        for case_index, (name, dataset, slice_indices) in enumerate(cases):
            tag = f"case{case_index:02d}"
            outputs = [os.path.join(args.out_root, sub, f"{tag}.npy")
                       for sub in ("ref",) + tuple(args.methods)]
            api_meta = dict(case=tag, subject=name, n_slices=len(slice_indices),
                            slice_index=slice_indices)
            if args.skip_existing and all(os.path.exists(p) for p in outputs):
                meta.append(api_meta)
                print(f"  {tag} {name}: exists, skipped")
                continue

            loader = DataLoader(dataset, batch_size=1, shuffle=False)
            seed = args.seed + case_index

            # 1) ground truth
            refs = []
            for batch in loader:
                x1, factor = batch[0], float(batch[1])
                refs.append(((x1[0, 0].numpy() / 2 + 0.5) * factor).astype(np.float32))
            np.save(os.path.join(args.out_root, "ref", f"{tag}.npy"), np.stack(refs))

            # 2) one pass per arm: the RNG is seeded once per subject, so both
            #    arms see the same Poisson realisations and the same CFM noise,
            #    slice by slice (paired, reproducible).
            for method in args.methods:
                torch.manual_seed(seed)
                noise = sample_initial_noise(args.steps, IMAGE_SIZE, device)
                torch.manual_seed(seed)
                momentum = MomentumState()   # carried over the subject's slices
                images = []
                for batch in loader:
                    x1, factor = batch[0].to(device), float(batch[1])
                    sinogram = poisson_sinogram(x1 / 2 + 0.5, radon, total_count)
                    if method == "hyfr":
                        out = hyfr_reconstruct(prior, radon, sinogram, noise,
                                               hyfr_cfg, momentum=momentum)
                    else:
                        out = pnpflow_reconstruct(prior, radon, sinogram, noise, pnp_cfg)
                    images.append((out[0, 0].cpu().numpy() * factor).astype(np.float32))
                np.save(os.path.join(args.out_root, method, f"{tag}.npy"),
                        np.stack(images))

            meta.append(api_meta)
            with open(os.path.join(args.out_root, "_case_map.json"), "w") as f:
                json.dump(dict(data=args.data, dose=total_count, cases=meta), f, indent=2)
            print(f"  {tag} {name}: {len(slice_indices)} slices done "
                  f"({time.strftime('%H:%M:%S')})", flush=True)

    print(f"[done] {args.out_root}")


if __name__ == "__main__":
    main()