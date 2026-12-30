#!/usr/bin/env python3
"""Small molecules: a mode or a build against its reference, from scored runs (score.py). DockQ does not cover them.

    python3 ligands.py [--subset=<file>] [--different-seeds] <reference run>[,<run>...]:<mode run>[,<run>...] [...]

The pairs, seeds and options are compare.py's. For the ligands of the top-ranked sample of each target:

  success    the change in the share placed correctly (FoldBench's rule: RMSD below 2 A and lDDT-PLI above 0.8), in points
  lDDT-PLI   the change in its mean

with 95% intervals from 20,000 resamples of the targets. There are only 31 such targets, so the intervals are wide: use six
seeds or more. There is no pass or fail here. An interval entirely below zero is a loss to look into."""
import csv
import math
import os
import sys

import numpy as np

if __package__:
    from . import compare, pool
    from .foldbench_eval import sample_id, top_samples
else:
    import compare
    import pool
    from foldbench_eval import sample_id, top_samples


def success(v):
    return v[0] < 2 and v[1] > 0.8


def top(run, wanted=None):
    """(target, chain, chain, ligand) -> (RMSD, lDDT-PLI) in the sample ranked first of the target"""
    with open(os.path.join(run, "eval/run/prediction_reference.csv"), newline="") as f:
        best, _ = top_samples(pool.selected(csv.DictReader(f), wanted))
    seen = {}
    with open(os.path.join(run, "eval/run/raw/interface_protein_ligand_ost.csv"), newline="") as f:
        for r in pool.selected(csv.DictReader(f), wanted):
            if r["pdb_id"] not in best or sample_id(r) != best[r["pdb_id"]]: continue
            try: v = float(r["rmsd"]), float(r["lddt-pli"])
            except (TypeError, ValueError): v = None
            if v is not None and not (all(map(math.isfinite, v)) and v[0] >= 0 and 0 <= v[1] <= 1):
                v = None
            k = (r["pdb_id"], r["native_chain_id_1"], r["native_chain_id_2"], r["ligand_id"])
            if k in seen and seen[k] != v:
                raise ValueError(f"{run}: conflicting ligand scores for {k} in top sample {best[k[0]]}")
            seen[k] = v
    return {k: v for k, v in seen.items() if v is not None}


def compare_pair(spec, ref, mode, wanted, different=False):
    mode = compare.match(spec, ref, mode, wanted, different)
    A, B = ([top(run, wanted) for run in runs] for runs in (ref, mode))
    pli, share, both, judged, extra, missing, rates = compare.rows(A, B, success, lambda v: v[1], different)
    if not both:
        sys.exit(f"{spec}: no ligand scored in both")
    print(f"{os.path.basename(os.path.normpath(mode[0]))}: {len(ref)} seeds{f' against {len(mode)}' if different else ''}, {len(share)} targets; "
          f"success {rates[0]:.1f}% in the reference, {rates[1]:.1f}% in the mode"
          + compare.absent(both, judged, extra, missing, "correct"))
    for name, x, form in (("success", share, "+.1f"), ("lDDT-PLI", pli, "+.4f")):
        lo, hi = compare.interval(x, np.random.default_rng(0))
        print(f"  {name:9s} {x[:, 1].sum() / x[:, 0].sum():{form}}  95% [{lo:{form}}, {hi:{form}}]" + ("  a loss" if hi < 0 else ""))


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        sys.exit(__doc__)
    try:
        specs, wanted, different = compare.options(sys.argv[1:])
        for args in pool.checked_pairs(specs, wanted, not different): compare_pair(*args, different=different)
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
