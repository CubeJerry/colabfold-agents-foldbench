# FoldBench check for the ColabFold GPU challenge

A fast build has to stay accurate. This repository lets you check yours the way we check ours: the same 150 inputs, the same
scorer, and the same two limits.

It holds:

- **The frozen inputs**, 150 [FoldBench](https://github.com/BEAM-Labs/FoldBench) targets as AlphaFold 3 job files with their
  alignments inside. Nobody has to search again, and everyone folds the same thing.
- **The code** to fold them with a `cf-af3` build, score them with FoldBench's own evaluation, and compare two builds.
- **Reference scores** of the December 8 program for OpenBind-0, 12 seeds.

This is a check of accuracy. For speed, see the [challenge](https://github.com/sokrypton/colabfold-agents/blob/main/CHALLENGE.md).

## 1. Get the inputs

```bash
git clone https://github.com/sokrypton/colabfold-agents-foldbench && cd colabfold-agents-foldbench
python3 get_inputs.py
```

It downloads 101 MB, unpacks 656 MB into `data/inputs/`, and checks every file against [`SHA256SUMS`](SHA256SUMS).

**Do not search the alignments again.** The server's databases change, so new alignments give other scores.

## 2. Set up the scorer (CPU, once)

```bash
mkdir -p fb

# FoldBench: its evaluation code and target lists, at the commit we use
git clone https://github.com/BEAM-Labs/FoldBench fb/src && git -C fb/src checkout 4273f68

# the experimental structures predictions are scored against: 1,522 mmCIF files, 1.1 GB, in the package
# FoldBench's authors share on Google Drive (the link in their README). Only scoring needs them, folding does not
python3 -m venv fb/py && fb/py/bin/pip install -r requirements.txt gdown
fb/py/bin/gdown 17KdWDXKATaeHF6inPxhPHIRuIzeqiJxS -O fb/gt.tar
echo "69d72dbbddaa4a6b4005220b8eafc09d1a0f7575dcf3783686e7847655f3e1c9  fb/gt.tar" | sha256sum -c && mkdir -p fb/gt && tar -xf fb/gt.tar -C fb/gt

# FoldBench's environment (OpenStructure 2.8, DockQ v2), with two pins its own file misses
micromamba create -y -p fb/ost -f fb/src/environment.yml && micromamba install -y -p fb/ost libboost=1.82 libtiff=4.4
```

`requirements.txt` needs Python 3.12 or newer.

## 3. Fold

First build the program you want to test, on the card itself: clone [colabfold-cuda](https://github.com/sokrypton/colabfold-cuda) with
`--recursive`, check out your branch, and run `bash build.sh af3`. It makes `cf-af3`. WARP's exact commands are in the
[challenge](https://github.com/sokrypton/colabfold-agents/blob/main/CHALLENGE.md#build-warp-for-the-accuracy-check).

One run folder a seed. Everything after `--` goes to `cf-af3`.

```bash
for s in 50 51 52 53 54 55; do
  python3 run.py --data=data --subset=subset.txt --model=openbind0 --seeds=$s \
      --binary=/path/to/colabfold-cuda/cf-af3 --run=runs/mine-s$s -- --fp8 --approx=2
done
```

**Name the mode in every run**, 16-bit with `--no-fp8`:

| branch | card | 16-bit | 8-bit |
|---|---|---|---|
| [`faster`](https://github.com/sokrypton/colabfold-cuda/tree/faster) | any | `-- --no-fp8 --approx=2` | `-- --fp8 --approx=2` |
| [WARP, `opus-55-opt-h100`](https://github.com/sokrypton/colabfold-cuda/tree/opus-55-opt-h100) | H100 | `-- --no-fp8 --approx=2` | `-- --approx=2` |

Do not rely on the default. `faster` is moving to WARP's flags, where an H100 folds in 8-bit unless `--no-fp8`. Until that lands, an
H100 run on `faster` with neither `--fp8` nor `--no-fp8` is 16-bit. The commands above mean the same before and after.
Token merging (`--toma`, on WARP's branch only) stays off unless it is what you are testing. Flags change, so check your branch's own
notes, and always report the full command.

- The settings are 10 recycles, 5 samples and 200 steps, the preprint's for OpenBind-0. For a model's own settings, use
  `--settings=--defaults`.
- Environment variables reach the program too (WARP's `AF3_…` switches). `run.json` records them with the settings, the
  program's checksum and the card.
- A run that stops can be started again; it skips the targets already folded.
- To try the setup first, use `--subset=subset-smoke.txt`, 30 of the 150 targets.
- The largest target has 2,455 tokens. If one does not fit your card, say so in your report: it counts as a failure.

## 4. Score

```bash
for s in 50 51 52 53 54 55; do
  fb/py/bin/python score.py --run=runs/mine-s$s --foldbench=fb/src --truth=fb/gt/ground_truth_20250520 --ost=fb/ost/bin
done
```

It writes `summary.csv` (success rate per task) and `coverage.csv` (how many interfaces could be scored). FoldBench's evaluation is
used unchanged. Five interfaces cannot be scored even with the crystal itself (two each in 7uyn and 8f60, one in
8ork); they count for nobody.

## 5. Compare

```bash
ref=$(printf 'reference/stock-28175e1d-openbind0-s%s,' 50 51 52 53 54 55)
mine=$(printf 'runs/mine-s%s,' 50 51 52 53 54 55)
fb/py/bin/python compare.py "${ref%,}:${mine%,}"
```

Both limits are on the **lower end of the 95% interval**, so a build has to show it is close, not just fail to look different:

| measure, over the interfaces of the top-ranked sample | within the limit when |
|---|---|
| change in mean DockQ | the whole interval is above **−0.02** |
| change in the share of acceptable interfaces (DockQ ≥ 0.23) | the whole interval is above **−2 points** |

The interval resamples targets, with all seeds of a target kept together. For scale, WARP's S5 build in 8-bit at `--approx=2`, on
seeds 50 to 55 against the reference here, gives −0.0111 [−0.0241, +0.0005] and −0.25 [−2.26, +1.70]: close, and not within either
limit.

**How to read the two.** For one model, the change in mean DockQ is the main result. The share is noisier, because a small shift in a
borderline structure flips it, and its limit suits several models pooled. In the
[preprint](https://www.biorxiv.org/content/10.64898/2026.11.29.770035v2)'s Table S5, the 8-bit OpenBind-0 package changed the share by
−0.5 points [−2.5, +1.4], which would miss the share limit here. So report both numbers with their intervals. A miss on the share alone
calls for more seeds, fixed in advance, or more models; it does not show that the build is worse.

**Do not judge a build by how far its structures move from another build's.** A homo-oligomer can form a different interface that is just
as valid, and a region that was low confidence to begin with moves freely. Neither makes a fold worse. Use DockQ against the experimental
structure, averaged over many targets and seeds. FoldBench's script searches the possible matchings of identical chains, so relabelled
copies are not penalised. A valid interface that the experiment does not show still scores low, so one target's change says little.

`python3 pool.py <reference>:<mode> …` pools the share over several models.

## Rules for a result others can trust

1. **Write down the build, the flags and the seeds before you fold.** Then look once, after all of them are scored.
2. **Do not add seeds** because a result is close, and do not pick the best of several builds on the seeds you report.
   Tune on some seeds, confirm on others.
3. **Six seeds or more.** One seed has 132 to 135 scored interfaces, too few to see a change of one point.
4. **Use one kind of card for both arms** if you can. The reference ran on H100 SXM and H200. On another card, fold the reference
   program there too.
5. **Keep every target.** Report the ones that failed.
6. Report both measures with their intervals, and say if token merging was on.

Post results in the [discussion](https://github.com/sokrypton/colabfold-agents/issues/8), with `run.json` and the output of
`compare.py`.

## Reference scores

`reference/stock-28175e1d-openbind0-s44` … `s55`: OpenBind-0, commit
[`28175e1d`](https://github.com/sokrypton/colabfold-cuda/commit/28175e1d780f023daffaee7b6ae2b880ef017560) in its default 16-bit
mode, 10 recycles, 5 samples, 200 steps. Each has the ranking score of every sample and the DockQ of every interface, all that
`compare.py` reads. Seeds 44 to 49 and 50 to 55 have both been used to judge builds already, so nothing stops a build from being
tuned to them. For an independent check, fold new seeds with both programs.

That program cannot read four of the 150 targets (8eqg, 8ork, 8t9u, 8x5v: more than 20 copies of a chain, or an unusual base), and
8iym gave no finite score at 5 of the 12 seeds. `run.json` lists them. `compare.py` judges the interfaces the reference scored, so
folding these four earns nothing and costs nothing.

## How the inputs were made

You do not need this to use them. `prepare.py` builds each job from its crystal structure with AlphaFold 3's own reader; `subset.py`
draws 150 of FoldBench's 1,522 targets, evenly over seven tasks and over size (72 to 2,455 tokens, median 401); `msa.py` searched the
ColabFold server once, on December 19, 2026. There are no templates, because a search today would find the targets themselves.
DNA and RNA chains have no alignment.

| task | targets drawn |
|---|---:|
| protein monomer | 30 |
| protein–ligand | 30 |
| protein–protein | 25 |
| antibody–antigen | 20 |
| protein–DNA | 20 |
| protein–RNA | 15 |
| protein–peptide | 10 |

The scores cannot be set beside FoldBench's leaderboard: that uses five seeds, all targets and other alignments.

## Sources and licences

- **Code:** from [colabfold-cuda](https://github.com/sokrypton/colabfold-cuda/tree/faster/bench/foldbench), under its
  [licence](LICENSE).
- **Targets and evaluation:** [FoldBench](https://github.com/BEAM-Labs/FoldBench), MIT. Sequences and structures are from the
  [Protein Data Bank](https://www.rcsb.org), CC0.
- **Alignments:** made by the [ColabFold](https://colabfold.com) server with MMseqs2 from UniRef30 (UniProt, CC BY 4.0) and
  ColabFold's environmental sequences. The databases' own terms apply to them.

Please cite FoldBench, ColabFold and MMseqs2 if you use these inputs in a publication.
