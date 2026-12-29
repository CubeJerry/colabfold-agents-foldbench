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
With --different-seeds the two sides may hold different seeds, and different numbers of them. Each interface is then reduced
to one mean DockQ and one share of seeds at 0.23 or better on each side, over that side's own seeds, and the interfaces are
compared; the targets are resampled as above. A seed of the mode without a score for an interface counts as not acceptable.
It is less precise than the same seeds on both sides, so use it when the reference cannot be folded again.
Exit status 0 when every model is within both limits. ligands.py compares small molecules, which DockQ does not cover."""
import os
import sys

import numpy as np

if __package__:
    from . import pool
else:
    import pool

DRAWS, CHUNK = 20000, 1000


def interval(rows, rng):
    s = np.concatenate([rows[rng.integers(len(rows), size=(CHUNK, len(rows)))].sum(1) for _ in range(DRAWS // CHUNK)])
    s = s[s[:, 0] > 0]
    return np.percentile(s[:, 1] / s[:, 0], (2.5, 97.5))


def run_seeds(run, wanted):
    found = pool.seed_ids(run, wanted)
    if len(found) != 1:      # (the top sample is the best of all seeds in a folder: two seeds there would count as one)
        sys.exit(f"{run}: {len(found)} seeds identified, and a run folder here holds one")
    return found


def compare(spec, wanted=None, different=False):
    return compare_pair(*pool.checked_pairs([spec], wanted, not different)[0], different=different)


def options(argv):
    """(pairs, targets, different): pool.py's arguments and --different-seeds"""
    return (*pool.arguments([a for a in argv if a != "--different-seeds"]), "--different-seeds" in argv)


def match(spec, ref, mode, wanted, different):
    """the mode's runs, in the reference's order of seeds unless the sides have different ones"""
    seeds = [[run_seeds(r, wanted) for r in side] for side in (ref, mode)]
    for side, runs in zip(seeds, (ref, mode)):
        if len(set().union(*side)) != sum(map(len, side)):
            sys.exit(f"{spec}: a seed twice among {', '.join(runs)}")
    if different:
        print("  seeds: reference " + " ".join(map(str, sorted(set().union(*seeds[0])))) + "; mode " + " ".join(map(str, sorted(set().union(*seeds[1])))))
        return mode
    if sorted(map(sorted, seeds[0])) != sorted(map(sorted, seeds[1])):
        sys.exit(f"{spec}: the two sides have different seeds, {[sorted(s) for s in seeds[0]]} and {[sorted(s) for s in seeds[1]]}. "
                 "To compare them all the same, add --different-seeds")
    return [mode[seeds[1].index(s)] for s in seeds[0]]


def rows(A, B, hit, value, different):
    """(mean rows, share rows), one row a target: how many, and the sum of the changes. A, B: one {key: score} a run"""
    if different:
        a, b = ({k: [d[k] for d in side if k in d] for k in set().union(*side)} for side in (A, B))
        both, judged = sorted(a.keys() & b.keys()), sorted(a)
        change = {k: np.mean([value(v) for v in b[k]]) - np.mean([value(v) for v in a[k]]) for k in both}
        flips = {k: sum(map(hit, b.get(k, ()))) / len(B) - np.mean([hit(v) for v in a[k]]) for k in judged}
    else:
        a, b = ({k + (i,): v for i, d in enumerate(side) for k, v in d.items()} for side in (A, B))
        both, judged = sorted(a.keys() & b.keys()), sorted(a)
        change = {k: value(b[k]) - value(a[k]) for k in both}
        flips = {k: int(k in b and hit(b[k])) - int(hit(a[k])) for k in judged}
    at = {t: i for i, t in enumerate(sorted({k[0] for k in judged}))}
    mean, share = np.zeros((len(at), 2)), np.zeros((len(at), 2))
    for k in both: mean[at[k[0]]] += (1, change[k])
    for k in judged: share[at[k[0]]] += (1, 100.0 * flips[k])
    return mean, share, len(both), len(judged), len(b.keys() - a.keys())


def compare_pair(spec, ref, mode, wanted, different=False):
    mode = match(spec, ref, mode, wanted, different)
    A, B = ([pool.top(run, wanted=wanted) for run in runs] for runs in (ref, mode))
    dockq, share, both, judged, extra = rows(A, B, lambda v: v >= pool.CUT, float, different)
    if not both:
        sys.exit(f"{spec}: no interface scored in both")
    unit = "interfaces, each the mean of its seeds" if different else "interface pairs"
    print(f"{os.path.basename(os.path.normpath(mode[0]))}: {len(ref)} seeds{f' against {len(mode)}' if different else ''}, {len(share)} targets, {both} {unit}"
          + (f", {judged - both} more the mode has no score for" if judged != both else "")
          + (f"; {extra} only the mode scored, left out" if extra else ""))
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
        specs, wanted, different = options(sys.argv[1:])
        sys.exit(0 if all([compare_pair(*args, different=different) for args in pool.checked_pairs(specs, wanted, not different)]) else 1)
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
