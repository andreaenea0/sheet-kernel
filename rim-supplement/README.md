# RIM for fine TIFXYZ surfaces

Fill isolated interior gaps from their surrounding XYZ coordinates on a CPU.
The output is a new surface. Inspect the proposed geometry before use.

From this directory with Python 3.12, run

    python -m pip install -r requirements.txt
    python -m unittest rim.test_cli rim.test_net
    python -m rim original.tifxyz repaired.tifxyz
    python -m rim original.tifxyz selected.tifxyz --mask selection.tif

The input directory contains meta.json with a positive two-element scale
[column, row] in samples per native voxel, and three float32 planes x.tif,
y.tif and z.tif. Coordinates are absolute XYZ in native voxels. Typical
scale is [0.5, 0.5]. If present, mask.tif must be a binary or uint8 visibility
mask at grid resolution or integer multiples of it. The optional selection
TIFF is a separate grid-sized binary or uint8 image. Select every pixel of
each desired gap with a nonzero value.

A negative or nonfinite coordinate marks a missing vertex. The program
preserves finite nonnegative XYZ, even under a hidden mask. It skips edge
gaps, partial selections, gaps wider or taller than five vertices and gaps
without a fully observed 13×13 context. Diagonal neighbors count as connected.
For a supported gap, the median visible spacing in each direction must be
1.4–2.8 voxels. A pitch failure stops the run and reports a location. Use
a selection mask to exclude that gap. No eligible repair also stops the run.
Existing destinations are refused. Unsupported sidecars and unknown metadata
fields are refused to avoid stale annotations in a new surface.

On success the command prints JSON with counts and a fresh UUID. It
preserves scale and recalculates bounds and area. In Python, use
`from rim.cli import repair_grid` and `new_xyz, changed, counts = repair_grid(xyz)`
for a float32 array shaped [rows, columns, 3]. The boolean grid `changed`
locates every edit. For pre-cut batches see `rim.engine.repair_windows`.

The model refines a discrete biharmonic solution using local differences and
a neural network evaluated under eight grid symmetries. It uses no CT or
network service at inference. Tests on artificial holes in measured charts
do not establish accuracy on naturally missing surfaces, folds or large tears.
The spacing guard cannot guarantee sheet identity or prevent triangle flips.

## Sources

The MIT license covers the original software. The packaged parameters
come from fitting 110,592 artificial gaps on 15 eligible PHerc. 139 charts
from [Samir Lerognon, ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k/tree/fabd0c5496d5584a5f4c5783ee60d471198e182f)
(MIT, shard 2, rows 0 through 14). No raw charts or scans are included.

Underlying scans by Giorgio Angelotti, Stephen Parsons, Sean Johnson,
Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone,
Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef
Nader, C. Seth Parker and W. Brent Seales, *Vesuvius Challenge – CT Scans
of Herculaneum Papyri*. See [Vesuvius Challenge data terms](https://scrollprize.org/data#licenses)
and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
Retain the applicable credits and restrictions on source material.

## Reproduce the geometry experiment

This project was developed with substantial assistance from OpenAI Codex,
including implementation and testing. One fixed training run uses PHerc. 139
only. All test holes are artificial. No naturally missing site has independent
ground truth in this experiment.

Use Python 3.12.14 on Linux. For reproduction, install NumPy 2.3.5,
SciPy 1.17.0, tifffile 2026.12.12 and PyArrow 21.0.0. Only training needs
PyTorch 2.9.1 CPU. The opening lines and SHARDS table in `source.py` give
the exact 16 ATLAS-15k files and two reference files to stage locally.
The model uses only XYZ during both fitting and prediction. Neither
the reference programs nor CT source volumes are needed.

```sh
sha256sum --check SHA256SUMS
python source.py --atlas DIR --plateplus plateplus.json --inputs atlas-inputs.json --out data
python experiment.py verify --data data --draws draws.npz
python experiment.py benchmark --data data --plateplus plateplus.json --out results.json
python experiment.py train --data data --draws draws.npz --out refit.npz
python experiment.py benchmark --data data --plateplus plateplus.json --weights refit.npz --out refit.json
```

Compare with `reference.json`. Training regenerates and checks the chart,
row, column, symmetry and side length for all 110,592 masks. The reported
run reproduced the weights byte for byte from the fixed PHerc. 139 inputs.
The metrics were replicated from retained XYZ windows. Source selection
is bound to the chart, mask, target and row hashes. Platform changes can
affect floating-point results.

PlatePlus comparisons use [eddieran's published scores](https://github.com/eddieran/vesuvius-ct-mend/tree/2e95fcde6d2c56e4945c953ba44e335b6963acee/evidence/atlas).
The 300 final and 900 development masks retain their original grouping.
We previously inspected these panels. The further 1,080 windows are from
12 different charts on six of those development papyri. Intervals describe
paired resampling of whole papyri and do not establish blind generalization.
RMSE is the square root of total squared Euclidean XYZ error in µm² divided
by the number of hidden vertices. Peak is the largest individual error.

The model lowers pooled RMSE against PlatePlus by 9.60% and 9.20% on the
two published panels. It loses on PHerc. 1451. On the additional windows,
it lowers RMSE by 13.0% against the plate solve and 3.51% against the
empirical kernel. This latter gain misses the 5% target, and the maximum
error rises from 29.60 to 34.09 µm against the kernel. The executable
declines one window because its pitch is outside the supported range.
The benchmark assigns the plate solve there to keep equal denominators
and reports results separately for supported windows.
