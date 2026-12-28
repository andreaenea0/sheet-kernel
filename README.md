# SheetKernel — geometry-only local papyrus gap repair

A small-gap interpolator for existing XYZ surface charts. It estimates the affine chart trend and a mixture of stationary, anisotropic and alternating covariance components from the visible coordinates only. Nine covariance computations (eight multiplicative variance updates, then one prediction) yield a conditional mean in a 3×3 or 5×5 central gap. No external weights, learned parameters, CT intensities, labels or ink scores. Observed vertices remain exactly unchanged. `repair.py` validates input and refuses noncentral holes. It is not a general mesh completion algorithm or a deployed 3D ink detector.

## Paired transfer experiment

Freeze: original `kernel28.py` SHA-256 `188247fdf11a2a88c6a9eebb9d4970feb10a404cbe66cb88251b4805a389ea18` (renamed `geometry_kernel.py`, byte exact), and the unchanged interpolation functions from `dense.py`, SHA-256 `d0994e87deaed847cead97efba37867d9959043a137f45c9039d856101e0335f` (reference extraction). Both MIT source. AI-assisted research, implementation and validation; submitted by Andrea Galesso.

We simulated enclosed holes on **algorithmically derived** public SheetVote TIFXYZ charts, not observed ground-truth papyrus or actual missing material. Three source scrolls, 60 distinct nonoverlapping 13×13 windows per scroll, each used at both hole sizes (360 masks, 6,120 hidden vertices). Selection used only source metadata and geometry validity, before model scoring. The windows are spaced by at least 20 native voxels in XYZ bounding boxes, independently per scroll, with nominal chart pitch 20 native voxels and CT pitches 8.64/9.362 µm. All are below the original highest-third boundary; no reserved coordinates used. The lower two thirds are geometry evaluation only, no training or 3D Ink evaluation. The secondary cohort PHerc0268 and PHerc0211 was fixed prospectively after PHerc0191 pilot; no changes to the kernel, model selection not made on the transfer cohort. Two gap sizes on the same window are correlated, not independent samples.

| Panel | Masks | Biharmonic RMSE (µm) | Kernel RMSE (µm) | Cases with peak error > 1 native voxel (plate → kernel) | Kernel wins |
|---|---:|---:|---:|---:|---:|
| PHerc0191 pilot | 120 | 8.2493 | 5.0811 | 56 → 32 | 97 |
| PHerc0268 transfer | 120 | 9.4198 | 5.7318 | 60 → 42 | 95 |
| PHerc0211 transfer | 120 | 9.2057 | 5.0606 | 66 → 30 | 105 |
| Transfer only | 240 | 9.3133 | 5.4066 | 126 → 72 | 200 |
| All | 360 | 8.9727 | 5.3003 | 182 → 104 | 297 |

Paired pooled RMSE decreases 40.93% overall (41.95% on prospective transfer); maximum point error 60.965→34.444 µm. Benchmark replay reproduced every numeric row exactly. Kernel wall time was about 11.87 s across 360 masks on one CPU thread versus 0.038 s for the much simpler sparse plate, so **this is an accuracy/robustness trade-off, not a speed improvement**. The kernel costs about 33 ms per small patch on that host. Results do not establish true CT surface accuracy, layer identity, new readable letters, independent adoption or whole-scroll performance; reconstructed patches may share failure modes and geometry conventions.

## Reproduction

Use Python 3.12.16 and the pinned dependency versions:

```sh
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest -v
# Download six public archives to ./source separately. Verify each SHA-256 in roster.json.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmark.py source --output reproduced.json
python repair.py masked_xyz.npy repaired_xyz.npy
```

Source archives are from [samvsnvsn/sheetvote patches-v1](https://github.com/samvsnvsn/sheetvote/releases/tag/patches-v1), named `PHerc0191_s2.zip`, `PHerc0191_s4.zip`, `PHerc0268_s2.zip`, `PHerc0268_s4.zip`, `PHerc0211_s2.zip`, `PHerc0211_s4.zip`, with exact digests in `roster.json`. The release states these derived geometry data are CC BY-NC 4.0; we do not redistribute them. Dataset terms remain separate from this MIT code, and readers must obtain the data from its original source. `roster.json` lists source archive hashes, public chart names and index windows; numeric receipts include aggregate and paired error metrics, no raw chart coordinates or output arrays. Exact source-only benchmark requires these original released files, not a newer revision.
