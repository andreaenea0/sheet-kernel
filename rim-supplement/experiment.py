"""Reproduce the CPU experiment after running source.py with --out data.

python experiment.py verify --data data --draws draws.npz
python experiment.py train --data data --draws draws.npz --out refit.npz
python experiment.py benchmark --data data --plateplus plateplus.json --out results.json
python experiment.py benchmark --data data --plateplus plateplus.json --weights refit.npz --out refit.json

Original RIM training and scoring code prepared with OpenAI Codex assistance.
Training uses only Samir Lerognon's ATLAS-15k PHerc0139 XYZ, shard 2 rows 0–14.
PlatePlus scores come from eddieran/vesuvius-ct-mend, external published rows.
All panels had prior exposure, including earlier kernel tests. The 1,080
additional windows reuse six development papyri. No PlatePlus refit.

Reference CPU run with Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0 and PyTorch
2.9.1+cpu (train only). Weight and prediction digests can vary by platform.
"""

import argparse
from functools import lru_cache
from hashlib import sha256
import json
import math
import os
from pathlib import Path

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
from scipy import sparse

import source
from rim import engine


SEED, UPDATES, BATCH = 281219, 2304, 48
DRAWS = "6bfaa00c99e11b9549dd24651066cd605e1f994cdc584c617a3b06625840c80e"
PANELS = {"holdout": ("dev",), "crossfit": ("first", "last"), "fresh": ("fresh",)}
# Bind each ordered row to its XYZ split. IDs repeat across development panels.
ROWS = {
    "dev": "339e8adc7fa59143008d17dafd2373ce0812afd03425447e1a890d69c9e77f0a",
    "first": "d407842f594f7a336545a3c4561320bf7795b3a7666862c023ee03d2cbacff33",
    "last": "ce082f7ae63627aa29dd278274363f65e776b55e1f839c74013f996995c62e5d",
    "fresh": "b869ac89c90a776b4dd73f12af8948c19ef93b2715674ea5893a3b2480dd605c",
}
PREDICTIONS = {
    "dev": "0e403e2d0d8fb93a0302bc20b951ecbd2b9942329500a31fe62192b33693588f",
    "first": "e89ed7613b1bb9b3aa921f4b40d1b823d5561cc30f6512c54cf474736e3c7b77",
    "last": "a1c8b9ea2139845ffa6d4d233b4a01c82aef1b879ff973b9c5960f727a7dc4af",
    "fresh": "08581c42d2ca3b99a8f54095890ba3493712fcb3c583658e09c59ce81c3de175",
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(array):
    return sha256(array.tobytes()).hexdigest()


def training_inputs(directory, manifest):
    """Regenerate every (chart, row, column, D4, hole side) from the seed."""
    keys = [f"2-{i}" for i in range(15)]
    with np.load(directory / "train.npz", allow_pickle=False) as archive:
        check(sorted(archive.files) == sorted(keys), "Expected 15 PHerc0139 charts")
        charts = [archive[k] for k in keys]
    for k, chart in zip(keys, charts, strict=True):
        check(source.npy(chart) == source.TRAIN[k] and chart.dtype == np.float32
              and np.isfinite(chart).all() and (chart >= 0).all(), f"Training chart {k}")
    with np.load(manifest, allow_pickle=False) as archive:
        draws = archive["draws"]
    check(draws.dtype == "<u2" and draws.shape == (UPDATES * BATCH, 5)
          and digest(draws) == DRAWS, "Unexpected training draw manifest")
    rng = np.random.default_rng(SEED)
    for i, draw in enumerate(draws):
        chart = rng.integers(len(charts))
        height, width, _ = charts[chart].shape
        expected = [chart, rng.integers(height - 12), rng.integers(width - 12),
                    rng.integers(8), 3 + 2 * ((i // BATCH) % 2)]
        if draw.tolist() != expected:
            raise ValueError(f"Training draw {i} does not match the seed")
    print(f"Verified {len(draws)} draws from {len(charts)} PHerc0139 charts", flush=True)
    return charts, draws.reshape(UPDATES, BATCH, 5)


def examples(charts, batch):
    side = int(batch[0, 4])
    patches = []
    for chart, row, col, symmetry, _ in batch.tolist():
        q = charts[chart][row:row + 13, col:col + 13]
        if symmetry >= 4:
            q = q[:, ::-1]
        patches.append(np.rot90(q, symmetry % 4))
    gold = np.stack(patches)
    hole = engine.R <= side // 2
    masked = gold.copy()
    masked[:, hole] = -1.
    inputs, plate, basis, scale = engine.feature(masked, hole)
    residual = (gold[:, hole] - plate[:, hole]) @ basis.transpose(0, 2, 1)
    return inputs, residual.astype("f"), scale[:, None, None].astype("f")


def network(nn):
    class Local(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Conv2d(20, 32, 1)
            self.units = nn.ModuleList(
                nn.Sequential(nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
                              nn.Conv2d(32, 32, 3, padding=1)) for _ in range(4))
            self.end = nn.Sequential(nn.SiLU(), nn.Conv2d(32, 3, 1))
            nn.init.zeros_(self.end[1].weight)
            nn.init.zeros_(self.end[1].bias)

        def forward(self, features, side):
            x = self.stem(features.permute(0, 3, 1, 2))
            for block in self.units:
                x = x + .5 * block(x)
            start = 5 - side // 2
            crop = slice(start, start + side)
            y = self.end(x)[:, :, crop, crop].permute(0, 2, 3, 1)
            return y.reshape(len(y), -1, 3)

    return Local()


def train(charts, batches, output):
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    model = network(torch.nn).to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00165, weight_decay=.008)
    total = 0.
    for i, batch in enumerate(batches):
        warmup = min(1., (i + 1) / 96)
        rate = .00165 * warmup * (.08 + .92 * (1. + math.cos(i * math.pi / UPDATES)) * .5)
        optimizer.param_groups[0]["lr"] = rate
        x, target, scale = map(torch.from_numpy, examples(charts, batch))
        optimizer.zero_grad(set_to_none=True)
        sq = (model(x, int(batch[0, 4])) * scale - target).square().sum(-1)
        loss = 20. * (torch.sqrt(sq + .0036) - .06 + .5 * sq).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        total += float(loss.detach())
        if (i + 1) % 288 == 0:
            print(f"Update {i + 1}, mean loss {total / 288:.6f}", flush=True)
            total = 0.
    with output.open("xb") as stream:
        np.savez(stream, **{k: v.numpy() for k, v in model.state_dict().items()})
    fingerprint = sha256(output.read_bytes()).hexdigest()
    print(json.dumps(dict(sha256=fingerprint, matches_release=fingerprint == engine.FINGERPRINT)))


@lru_cache(maxsize=8)
def plate_system(mask):
    """Fixed-boundary discrete Laplacian least squares, solved in float64."""
    hidden = np.frombuffer(mask, dtype=bool)
    centers = np.arange(169).reshape(13, 13)[1:-1, 1:-1].ravel()
    identity = sparse.eye(169, format="csr")
    lap = 4 * identity[centers] - sum(identity[centers + k] for k in (-13, -1, 1, 13))
    free = lap[:, hidden]
    return sparse.linalg.splu((free.T @ free).tocsc()), -free.T @ lap


def biharmonic(grid, missing):
    solve, rhs = plate_system(missing.tobytes())
    xyz = grid.astype(float)
    xyz[missing] = 0.
    xyz[missing] = solve.solve(rhs @ xyz.reshape(-1, 3))
    return xyz.astype("f")


@lru_cache(maxsize=8)
def components(mask):
    """Affine trend and covariance components of the empirical Bayes baseline."""
    missing = np.frombuffer(mask, dtype=bool)
    y, x = np.indices((13, 13)).reshape(2, -1) - 6.
    trend = np.column_stack((np.ones(x.size), x, y))
    dx, dy = [v[:, None] - v[None, :] for v in (x, y)]

    def gaussian(a, b):
        return np.exp(-.5 * ((dx / a)**2 + (dy / b)**2))

    basis = [np.eye(x.size)] + [gaussian(a, a) for a in (.7, 1.5, 3., 6.)]
    for a, b in ((.35, 4), (.85, 6), (1.7, 7), (.75, 2)):
        basis.extend([gaussian(a, b), gaussian(b, a)])
    basis.extend(np.cos(np.pi * dx) * gaussian(a, b) for a, b in ((3, 2), (6, 6)))
    cov = np.stack(basis)
    cov /= (2.01 - cov[:, 0, 1] - cov[:, 0, 13])[:, None, None]
    known = cov[:, ~missing]
    return (known[:, :, ~missing].reshape(len(cov), -1),
            known[:, :, missing].reshape(len(cov), -1), trend[~missing], trend[missing])


def kernel(grid, missing):
    basis, cross, visible, hidden = components(missing.tobytes())
    xyz = grid[~missing].astype(float)
    n = len(xyz)
    weights = np.ones(len(basis))
    for i in range(9):
        cov = (weights @ basis).reshape(n, n)
        cov.flat[::n + 1] += 1.e-6
        inv = np.linalg.inv(cov)
        trend = inv @ visible
        fit = np.linalg.solve(visible.T @ trend, trend.T)
        projection = inv - trend @ fit
        residual = projection @ xyz
        if i < 8:
            energy = basis @ (residual @ residual.T).ravel()
            weights *= np.sqrt(np.maximum(energy / (basis @ projection.ravel()), 1.e-8))
            weights /= weights.mean()
    out = grid.copy()
    out[missing] = hidden @ (fit @ xyz) + (weights @ cross).reshape(n, -1).T @ residual
    return out


def forward(x):
    """Use only masked XYZ. The benchmark credits the plate at a pitch refusal."""
    missing = x[..., 0] < 0
    visible = x.astype(float)
    visible[missing] = np.nan
    steps = [np.diff(visible, axis=a) for a in (1, 2)]
    pitch = np.column_stack([np.nanmedian(np.linalg.norm(d, axis=-1), axis=(1, 2))
                             for d in steps])
    accepted = ((pitch >= 1.4) & (pitch <= 2.8)).all(1)
    regular = np.linalg.norm(np.nanmean(steps[1], axis=(1, 2)), axis=-1) >= 1.2
    predictions = {}
    for method in (biharmonic, kernel):
        predictions[method.__name__] = np.stack([method(g, m) for g, m in zip(x, missing)])
    # Equal denominator only. The deployed program refuses unsupported spacing.
    rim = predictions["biharmonic"].copy()
    rim[accepted] = engine.repair_windows(x[accepted], missing[accepted])
    predictions["rim"] = rim
    for name, result in predictions.items():
        check(result[~missing].tobytes() == x[~missing].tobytes()
              and np.isfinite(result).all() and (result >= 0).all(), name)
    return predictions, pitch, accepted, regular


def predict(directory, part):
    rows = json.loads((directory / f"{part}.json").read_bytes())
    keys = ["scroll", "um", "chart", "x", "y", "n", "shape"]
    if part != "fresh":
        keys += ["id", "band"]
    payload = json.dumps([[r[k] for k in keys] for r in rows], separators=(",", ":"))
    check(sha256(payload.encode()).hexdigest() == ROWS[part], f"Metadata for {part}")
    with np.load(directory / f"{part}.npz", allow_pickle=False) as archive:
        x = archive["x"]
    check(x.dtype == np.float32 and x.shape == (len(rows), 13, 13, 3)
          and digest(x) == source.INPUTS[part], f"Masked XYZ for {part}")
    missing = x[..., 0] < 0
    check(np.array_equal(missing.sum((1, 2)), [r["n"] for r in rows])
          and all(r["scroll"] != "PHerc0139" for r in rows), "Evaluation sites")
    outputs, pitch, accepted, regular = forward(x)
    refused = np.flatnonzero(~accepted).tolist()
    check(refused == ([111] if part == "fresh" else []), "Unexpected pitch refusal")
    hashes = {k: digest(v[missing]) for k, v in outputs.items()}
    record = dict(sha256=hashes, matches_original_rim=hashes["rim"] == PREDICTIONS[part],
                  refused=[dict(index=i, scroll=rows[i]["scroll"], pitch=pitch[i].tolist())
                           for i in refused])
    print(f"{part} RIM {hashes['rim']}, refused {refused}", flush=True)
    return rows, x, outputs, accepted, regular, record


def unit(v):
    norm = np.linalg.norm(v, axis=-1)
    return v / np.maximum(norm[..., None], 1.e-12), norm > 1.e-6


def triangles(g):
    a, b = g[:, :-1, :-1], g[:, :-1, 1:]
    c, d = g[:, 1:, :-1], g[:, 1:, 1:]
    return unit(np.stack([np.cross(b - a, d - a), np.cross(d - a, c - a)], 3))


def measurements(rows, x, gold, predictions, published):
    """Per-window squared XYZ errors in µm² and peak distances in µm."""
    h = x[..., 0] < 0
    check(np.array_equal(gold[~h], x[~h]), "Visible XYZ differ from reference")
    um = np.array([r["um"] for r in rows])
    g = gold.astype(float)
    if published is None:
        dy, dx = np.gradient(g, axis=(1, 2))
        normal, good = unit(np.cross(dx, dy))
        check(good[h].all(), "Undefined reference normal")
        basis, valid = triangles(g)
        a, b = h[:, :-1, :-1], h[:, :-1, 1:]
        c, d = h[:, 1:, :-1], h[:, 1:, 1:]
        use = valid & np.stack([a | b | d, a | c | d], 3)
    metrics = {}
    for name, xyz in predictions.items():
        v = (xyz - g) * um[:, None, None, None]
        sq = (v * v).sum(-1)
        m = dict(sse=sq.sum((1, 2)), peak=np.sqrt(sq.max((1, 2))))
        if published is None:
            along = np.square((v * normal).sum(-1))
            direction, ok = triangles(xyz.astype(float))
            dot = (basis * direction).sum(-1)
            angle = np.rad2deg(np.arccos(dot.clip(-1., 1.)))
            m.update(normal=along.sum((1, 2)), tangent=(sq - along).clip(min=0.).sum((1, 2)),
                     triangles=use.sum((1, 2, 3)), angle=(angle * use).sum((1, 2, 3)),
                     flips=((dot < 0.) & use).sum((1, 2, 3)), degenerate=(~ok & use).sum((1, 2, 3)))
        metrics[name] = m
    if published is not None:
        refs = {(r["scroll"], r["id"]): r for r in published}
        ordered = [refs.pop((r["scroll"], r["id"])) for r in rows]
        check(not refs and all(q[k] == r[k] for q, r in zip(ordered, rows)
                               for k in ("um", "band", "n")), "Published site alignment")
        for field in ("ss", "peak"):
            plain = np.array([r[field]["plate"] for r in ordered])
            actual = metrics["biharmonic"]["sse" if field == "ss" else "peak"]
            if field == "ss":
                n = h.sum((1, 2))
                plain, actual = np.sqrt(plain / n), np.sqrt(actual / n)
            check(np.abs(plain - actual).max() < .02, "Published plate mismatch over 0.02 µm")
        metrics["plateplus"] = dict(sse=np.array([r["ss"]["plus"] for r in ordered]),
                                    peak=np.array([r["peak"]["plus"] for r in ordered]))
    return metrics


def compare(report, method):
    """Descriptive paired resampling by whole papyrus within this panel."""
    families = report["families"]
    n = len(families)
    points = np.array([s["points"] for s in families.values()])
    pair = np.array([[s["scores"][k]["rmse"] for k in (method, "rim")]
                     for s in families.values()])
    wins = int((pair[:, 1] < pair[:, 0]).sum())
    macro = pair.mean(0).tolist()

    def gain(weights):
        error = weights @ (points[:, None] * pair**2)
        return (1. - np.sqrt(error[:, 1] / error[:, 0])) * 100

    samples = np.random.default_rng(20261229).multinomial(n, np.ones(n) / n, 20000)
    interval = np.percentile(gain(samples), [2.5, 97.5])
    leave_one = gain(1. - np.eye(n))
    full = report["all"]
    base, rim = [full["scores"][k] for k in (method, "rim")]
    tests = dict(five_percent=rim["rmse"] <= .95 * base["rmse"], macro=macro[1] < macro[0],
                 paired=2 * base["rim_wins"] > full["holes"], papyri=2 * wins > n,
                 tail=rim["over"] <= base["over"])
    if "regular" in report:
        subset = report["regular"]["scores"]
        tests["regular"] = subset["rim"]["rmse"] < subset[method]["rmse"]
    else:
        tests["study"] = n >= 5
    result = dict(macro=macro, families_won=wins, tests=tests, passed=all(tests.values()),
                  percent_reduction=100 * (1. - rim["rmse"] / base["rmse"]),
                  paired_papyrus_percentile95_pct=interval.tolist(),
                  delete_one_papyrus_pct=[float(leave_one.min()), float(leave_one.max())])
    if "mixed" in report:
        mixed = report["mixed"]["scores"]
        result["mixed"] = (mixed["rim"]["rmse"] < mixed[method]["rmse"]
                           and mixed["rim"]["over"] <= mixed[method]["over"])
    return result


def summarize(rows, metrics, accepted, regular):
    sizes = np.array([r["n"] for r in rows])
    um = np.array([r["um"] for r in rows])

    def score(i):
        total = int(sizes[i].sum())
        scores = {}
        rim_sq = metrics["rim"]["sse"][i]
        rim_fail = metrics["rim"]["peak"][i] > um[i]
        for name, m in metrics.items():
            sq, peak = m["sse"][i], m["peak"][i]
            fail = peak > um[i]
            sse = math.fsum(sq)
            s = dict(rmse=math.sqrt(sse / total), sse=sse, peak=float(peak.max()),
                     over=int(fail.sum()), median=float(np.median(np.sqrt(sq / sizes[i]))),
                     p95=float(np.quantile(peak, .95)), p99=float(np.quantile(peak, .99)))
            if name != "rim":
                s.update(rim_wins=int((rim_sq < sq).sum()), rim_losses=int((rim_sq > sq).sum()),
                         ties=int((rim_sq == sq).sum()), new_over_voxel=int((rim_fail & ~fail).sum()),
                         fixed_over_voxel=int((~rim_fail & fail).sum()))
            if "triangles" in m:
                count = int(m["triangles"][i].sum())
                s.update(normal=math.sqrt(m["normal"][i].sum() / total),
                         tangent=math.sqrt(m["tangent"][i].sum() / total),
                         triangles=count, mean_angle=float(m["angle"][i].sum() / count),
                         flips=int(m["flips"][i].sum()), degenerate=int(m["degenerate"][i].sum()))
            scores[name] = s
        return dict(holes=int(i.sum()), points=total, scores=scores)

    def groups(key):
        values = np.array([r[key] for r in rows])
        return {str(k): score(values == k) for k in np.unique(values)}

    report = dict(all=score(np.ones(len(rows), bool)), supported=score(accepted),
                  families=groups("scroll"), shapes=groups("shape"))
    if "plateplus" in metrics:
        report.update(primary="plateplus", regular=score(regular), bands=groups("band"))
    else:
        mixed = np.array([r["shape"].startswith("mixed") for r in rows])
        report.update(primary="biharmonic", mixed=score(mixed), charts=groups("chart"))
    report["decisions"] = {name: compare(report, name) for name in metrics if name != "rim"}
    return report


def benchmark(directory, plateplus, weights=None):
    # Keep optional refits local to this run. The release fingerprint remains fixed.
    original = engine.WEIGHTS, engine.FINGERPRINT
    try:
        if weights:
            engine.WEIGHTS = weights
            engine.FINGERPRINT = sha256(weights.read_bytes()).hexdigest()
            engine._load.cache_clear()
        predictions = {part: predict(directory, part) for part in ROWS}
        fingerprint = engine.FINGERPRINT
    finally:
        engine.WEIGHTS, engine.FINGERPRINT = original
        engine._load.cache_clear()

    # Open targets and published scores only after all predictions are fixed.
    pub = source.reference(plateplus)
    result = dict(weights=fingerprint, release_weights=fingerprint == engine.FINGERPRINT,
                  plateplus_sha256=source.PLATEPLUS,
                  predictions={k: v[-1] for k, v in predictions.items()},
                  units="µm for distances, µm² for SSE, degrees for angles, voxels for pitch",
                  over="Holes with peak error strictly above one native voxel",
                  median="Per-hole RMSE median. p95 and p99 are quantiles of per-hole peaks",
                  macro="Equal-papyrus mean RMSE in [comparator, RIM] order",
                  regular="Norm of the mean visible column displacement at least 1.2 voxels",
                  supported="Median visible row and column spacings both in [1.4, 2.8] voxels",
                  fallback="Only the benchmark assigns biharmonic at the one refusal. The supported subset excludes it.",
                  uncertainty="Descriptive paired bootstrap with 20,000 whole-papyrus resamples per panel, seed 20261229")
    for name, parts in PANELS.items():
        rows, inputs, outputs, accepted, regular, _ = zip(*(predictions[p] for p in parts))
        gold = []
        for part in parts:
            with np.load(directory / f"{part}.npz", allow_pickle=False) as archive:
                g = archive["g"]
            check(g.dtype == np.float32 and g.shape == predictions[part][1].shape
                  and digest(g) == source.GOLD[part], f"Reference XYZ for {part}")
            gold.append(g)
        rows = [r for part in rows for r in part]
        y = {k: np.concatenate([out[k] for out in outputs]) for k in outputs[0]}
        panel = {"holdout": "heldout", "crossfit": "development"}.get(name)
        published = pub[panel]["rows"] if panel else None
        metrics = measurements(rows, np.concatenate(inputs), np.concatenate(gold), y, published)
        result[name] = summarize(rows, metrics, np.concatenate(accepted), np.concatenate(regular))
        scores = result[name]["all"]["scores"]
        print(name, {k: round(s["rmse"], 6) for k, s in scores.items()}, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description="Reproduce RIM training or score fixed weights")
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("verify", "train", "benchmark"):
        command = commands.add_parser(name)
        command.add_argument("--data", type=Path, required=True)
        if name != "verify":
            command.add_argument("--out", type=Path, required=True)
        if name == "benchmark":
            command.add_argument("--plateplus", type=Path, required=True)
            command.add_argument("--weights", type=Path, help="Optional refit in NPZ format")
        else:
            command.add_argument("--draws", type=Path, required=True)
    args = parser.parse_args()
    if args.action != "verify" and args.out.exists():
        parser.error("Choose an unused output path")
    if args.action == "benchmark":
        results = benchmark(args.data, args.plateplus, args.weights)
        with args.out.open("x", encoding="utf-8") as stream:
            json.dump(results, stream, indent=2, allow_nan=False)
            stream.write("\n")
    else:
        charts, batches = training_inputs(args.data, args.draws)
        if args.action == "train":
            train(charts, batches, args.out)


if __name__ == "__main__":
    main()
