# SheetKernel: small enclosed natural gaps

This opt-in extension to [SheetKernel](https://github.com/andreaenea0/sheet-kernel/tree/93036c481917a89126a133702c5a3ee1c3c28e2b) adds an interface for one 4-connected hole of 1–25 missing vertices in a 13×13 float32 XYZ chart. All missing coordinates must equal `-1`, observed coordinates must be finite and nonnegative, and the outer two rings must remain intact. The existing centered-square interface and covariance kernel are unchanged. The new interface rejects malformed input and verifies bitwise preservation of every observed coordinate before returning finite, nonnegative coordinates.

AI-assisted research, implementation and validation; contributor Andrea Galesso (`andreaenea0`). MIT source license as in the parent repository. The geometry source is [SheetVote's public `patches-v1` release](https://github.com/samvsnvsn/sheetvote/releases/tag/patches-v1) (CC BY-NC 4.0); source geometry and derived coordinate arrays are not redistributed here. Obtain the six exact source archives named and identified by SHA-256 in the existing `roster.json`, directly under their stated dataset terms. MIT code licensing does not alter the separate dataset license.

## Geometry experiment

A fixed source scan of 600 PHerc0191 charts, excluding the charts used in its complete-grid roster, returned three small, enclosed irregular hole shapes: 20, 22, and 14 missing vertices. Selection used geometry validity only, before evaluating predictions. For each of the previously used complete-grid cohorts PHerc0268 and PHerc0211, apply the shape with index `i % 3` to the original roster window `i`. All six archive digests and all 120 complete-grid digests matched the existing roster, and bounding boxes were rechecked for at least 20 native voxels of separation within each cohort. The source and target charts lie below the original upper-third boundaries. The 120 tests therefore use **new artificial missingness masks on previously used complete grids**, not new independent complete-grid holdouts. These are algorithmically derived surface coordinates, not physical ground truth for missing material.

| Cohort | Masks | Biharmonic RMSE (µm) | Kernel RMSE (µm) | Peak above one native voxel (plate → kernel) | Kernel wins |
|---|---:|---:|---:|---:|---:|
| PHerc0268 | 60 | 6.9261 | 3.4518 | 31 → 12 | 48 |
| PHerc0211 | 60 | 7.2601 | 3.9843 | 29 → 9 | 56 |
| Pooled | 120 | 7.0951 | 3.7276 | 60 → 21 | 104 |

Pooled RMSE is 47.46% lower over 2,240 hidden vertices. All three morphology groups improve pooled RMSE; maximum Euclidean point error decreases from 36.7824 to 25.2142 µm. Each completed result preserves all visible coordinate bits and matches the unmodified covariance predictor. Runtime is an accuracy trade-off, not a speedup: one measured CPU replay took 2.47 s across the kernel's 120 repairs versus 0.040 s for the biharmonic interpolation.

The three actual incomplete source windows were also filled by the same new interface. The 170 triangles incident to their missing vertices have positive signed area when projected against the corresponding local affine chart orientation; the largest new edge divided by the observed median is 1.243 (biharmonic 1.135). This is a limited local geometric diagnostic, not proof of absence of folds, true gap recovery, layer identity, or CT alignment. No ink labels, CT intensities, reserved-region training, new text, independent adoption, or whole-scroll reconstruction claim is made. Only three observed mask morphologies were tested.

## Reproduce

From this repository root (using Python 3.12.16):

```sh
python -m pip install -r requirements-natural.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v test_repair_enclosed.py
# Place the six original, digest-pinned archives in ./source/.
python selection.py . ./source
python benchmark_natural.py . ./source --output reproduced-natural-gaps.json
python repair_enclosed.py masked_xyz.npy repaired_xyz.npy
sha256sum -c NATURAL_GAPS.sha256
```

`receipts/natural-gaps-selection.json` records the selected source chart identifiers, component indices, chart-window offsets, sizes and binary-mask digests. `receipts/natural-gaps-aggregate.json` records aggregate and per-cohort/per-morphology values, runtimes, exact source/output digests for the actual gaps and geometry diagnostics; no geometry arrays. Two native CPU replays reproduced the complete paired error rows and actual-gap outputs exactly except wall time. Tests verify invalid-mask rejection and exact legacy centered-square output. The benchmark generates all 120 detailed paired error rows locally.
