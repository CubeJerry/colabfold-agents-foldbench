#!/usr/bin/env python3
"""Two accuracy limits for a mode or a build against its reference, from scored runs (score.py), paired by seed.

    python3 compare.py [--subset=<file>] <reference run>[,<run>...]:<mode run>[,<run>...] [...]

One pair of lists a model, one run folder a seed, the same seeds on each side in any order. For each model, over the interfaces of the
top-ranked sample (interfaces of protein with protein, antibody, peptide, DNA and RNA):

  mean DockQ         the change, and its 95% interval; within the limit when the whole interval is above -0.02
  share acceptable   the change in the share with DockQ >= 0.23, in points; within the limit when the whole interval is above -2

The interval is a paired bootstrap: 20,000 resamples of the targets, all seeds of a target together. The interfaces judged are
those the reference scored: one the mode has no score for counts as not acceptable, and is left out of the mean; one only the
mode scored is left out. Both counts are printed.
The two sides must have been asked for the same targets. To compare fewer, as after a run of subset-smoke.txt, name the list
with --subset: both sides are held to it, and a target of the list without a score still counts against the mode.
Exit status 0 when every model is within both limits."""
import csv
import os
import sys

import numpy as np

import pool

DRAWS, CHUNK = 20000, 1000


def interval(rows, rng):
    s = np.concatenate([rows[rng.integers(len(rows), size=(CHUNK, len(rows)))].sum(1) for _ in range(DRAWS // CHUNK)])
    s = s[s[:, 0] > 0]
    return np.percentile(s[:, 1] / s[:, 0], (2.5, 97.5))


def run_seeds(run):
    with open(os.path.join(run, "eval/run/prediction_reference.csv")) as f:
        found = {int(r["seed"]) for r in csv.DictReader(f)}
    if len(found) != 1:      # (the top sample is the best of all seeds in a folder: two seeds there would count as one)
        sys.exit(f"{run}: {len(found)} seeds scored, and a run folder here holds one")
    return found


def compare(spec, wanted=None):
    return compare_pair(*pool.checked_pairs([spec], wanted)[0], wanted)


def compare_pair(spec, ref, mode, wanted=None):
    seeds = [[run_seeds(r) for r in side] for side in (ref, mode)]
    for side, runs in zip(seeds, (ref, mode)):
        if len(set().union(*side)) != sum(map(len, side)):
            sys.exit(f"{spec}: a seed twice among {', '.join(runs)}")
    if sorted(map(sorted, seeds[0])) != sorted(map(sorted, seeds[1])):
        sys.exit(f"{spec}: the two sides have different seeds, {[sorted(s) for s in seeds[0]]} and {[sorted(s) for s in seeds[1]]}")
    mode = [mode[seeds[1].index(s)] for s in seeds[0]]
    A, B = ({k + (i,): v for i, run in enumerate(runs) for k, v in pool.within(pool.top(run), wanted).items()} for runs in (ref, mode))
    both, judged = sorted(A.keys() & B.keys()), sorted(A)
    if not both:
        sys.exit(f"{spec}: no interface scored in both")
    at = {t: i for i, t in enumerate(sorted({k[0] for k in judged}))}
    dockq, share = np.zeros((len(at), 2)), np.zeros((len(at), 2))
    for k in both:
        dockq[at[k[0]]] += (1, B[k] - A[k])
    for k in judged:
        share[at[k[0]]] += (1, 100.0 * (int(B.get(k, 0) >= pool.CUT) - int(A.get(k, 0) >= pool.CUT)))
    print(f"{os.path.basename(os.path.normpath(mode[0]))}: {len(ref)} seeds, {len(at)} targets, {len(both)} interface pairs"
          + (f", {len(judged) - len(both)} more the mode has no score for" if len(judged) != len(both) else "")
          + (f"; {len(B.keys() - A.keys())} only the mode scored, left out" if B.keys() - A.keys() else ""))
    ok = True
    for name, x, limit, form in (("mean DockQ", dockq, -0.02, "+.4f"), ("share acceptable", share, -2.0, "+.2f")):
        lo, hi = interval(x, np.random.default_rng(0))
        good = lo > limit
        ok &= bool(good)
        print(f"  {name:17s} {x[:, 1].sum() / x[:, 0].sum():{form}}  95% [{lo:{form}}, {hi:{form}}]  "
              f"{'within' if good else 'NOT within'} the limit of {limit:g}")
    return ok


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        sys.exit(__doc__)
    try:
        specs, wanted = pool.arguments(sys.argv[1:])
        sys.exit(0 if all([compare_pair(*args, wanted) for args in pool.checked_pairs(specs, wanted)]) else 1)
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
