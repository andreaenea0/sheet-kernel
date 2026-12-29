"""Build RIM inputs locally with Python 3.12, NumPy 2.3.5 and PyArrow 21.0.0.

python source.py --atlas DIR --plateplus plateplus.json --inputs atlas-inputs.json --out OUT

Stage these raw files separately. No network access or CT data is needed here.
For each index i in SHARDS put train-{i:05d}-of-00018.parquet in DIR from
https://huggingface.co/datasets/Qualzz20/ATLAS-15k/resolve/fabd0c5496d5584a5f4c5783ee60d471198e182f/data/train-{i:05d}-of-00018.parquet
(Samir Lerognon, ATLAS-15k). SHARDS lists whole-file SHA-256 digests.

PlatePlus references by eddieran/vesuvius-ct-mend, commit
2e95fcde6d2c56e4945c953ba44e335b6963acee. For the GitHub blob URLs use
Accept: application/vnd.github.raw+json and preserve raw bytes.
--plateplus https://api.github.com/repos/eddieran/vesuvius-ct-mend/git/blobs/84b54db14d03b625bd6c39580c5e2beca86bca05
--inputs https://api.github.com/repos/eddieran/vesuvius-ct-mend/git/blobs/ff44498600e9576c4ce71ecf312952e3f7c206cb
See PLATEPLUS and CHARTS for the corresponding SHA-256 digests.

OUT receives train.npz (15 PHerc0139 charts) and four NPZ/JSON pairs.
dev is the 300 final sites, first + last are the 900 development sites,
fresh is 1,080 additional masks on six of those same development papyri.
x and g are masked and original float32 XYZ in voxel units, respectively.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path

import numpy as np


PLATEPLUS = "03256ca83e4b632d7bd032245f40b20b899366f5269fb1c95251cee0a69fe7aa"
CHARTS = "b3af5d4595376426fdaf67a099681bb8868e068b3f5d5eb0249b90cd2cab6b5a"
SHARDS = {
    0: "d2e37059ef9475cf6b0bc2a9780b49390f13d164ae7eb2f0c1d84a1537443e1a",
    1: "dd5e8b2cb63f99b6762bdc0cdf521b4db3377eeaa1bfe57d1fb34da1acfc07d6",
    2: "d6013381748c4610206a8c21ae4a043d9823aa05f2087782cf2542452e52e389",
    3: "d67b990ec932ff525f5c74316dcb39f40bd65260e4a30ffaf5c1496f43fdba6e",
    4: "a51f7e395492f000e85274898f1c7143596d395f29a984cf39ff96f0a376daa2",
    5: "c7abd9680ab771ac0abfbabec5e60b120525592da703e3d9b856d1d82404f87c",
    6: "cacf6215db185110d69934f36392402c7be37833e151ddb092f40b5e7241e8f3",
    7: "26417073245f3ee77a45b297ddc8d1c72ccb8a35426ebbcf2ecd538050c0c424",
    9: "3d09ff36d8f1de45a31ec9b49b18fe84522a8c7d202146a06287fef99322e04e",
    10: "cf1eba59098a7e284d1d4b7e3355472f6fffcaaa7da9e2a5ea3c4bdfb82af27b",
    11: "ab1125335fc5147c4d9f5841c27dd5b32cf546a88a7555102bf1e63b73f3c17c",
    12: "e3bcf7f5e59c148657ab4b38a0ee3ab47b15e23007241ce732707a4f8f61a431",
    13: "a20510a202052d5553ea6d3fe62a8b8749777c4a6b53018c1549760c420e39e3",
    14: "2682435025c41643331d1721961883e391541ec9a0a95d2e3f1055fa4cf9ad02",
    15: "f0c4b976d20acf265b57f2c8114033a803626db8fa3c21f9d92d604618ca948e",
    17: "6ba0521cadf72524c5c6c5fd47c1697ee87aa4ef50e2c9a2a1d9cd2c9401e241",
}
TRAIN = {
    "2-0": "bd5c73419898c388cc79e17a16133af37d617cdf4a70d345d82b2bbda357d084",
    "2-1": "5bdaf54e1fcb73d9ee2ba7a5800a05c034d255d8527221dbc3418df260eee4c7",
    "2-2": "0518d4cca395f62bfa2450655c3df6b88752991f4a265b4711023e8a1eab7a0a",
    "2-3": "46d1475e2bbc81dbbc361bb13fa0a73a61e48731eadd4bb2deab4d5c3f340417",
    "2-4": "2cde4cda850084cd3d7454a65de867cdfe244ca1bf0e730b6d05dd696a52eab1",
    "2-5": "a206fca1e77dc088c8c4411f5cad0c214c2ab4c2cac0eac6aca4dd62f7f15657",
    "2-6": "0100602a3bbedde1f7fac44ec3a04e7eac4cfaefd284041b9f966a9ec3ab6908",
    "2-7": "8a575f041c0f803846b061940699be1aba42093d1eb3a6c6dd4d165126fca1a0",
    "2-8": "00940060714f9dad30ccdc55b7a079933eec9169c7be54931f63b83951f27ed8",
    "2-9": "6830e3bfc659460d9d05412e756e08af3b0b928bc1bdd42b52b16462c9a51703",
    "2-10": "888187a24abed203fb1f9eae23ebcb537e4c8905c6ca3ad82fab1b2a3df78550",
    "2-11": "a250ec04e3c1faa4e3dfb8ec912bf2525d674caa58be54ab592d7c51636d7351",
    "2-12": "ac430469d1f1c23f14daac55337f39b1afd15fc12360f58fb2055c90caf2bca3",
    "2-13": "f98e63ceb1b85aa38dd2234a2cbb47df8a4f0528f53adfe403f95dd8cc1d5a0a",
    "2-14": "4872795a72e31793e42c9ffc1cc2dd8e7cb14a7da1b05554ac6380f4f673d3ac",
}
INPUTS = {
    "dev": "c3493e4f874459ec186ae2d3943e0d5b84163cb08b1a6b471948cda6015d93e8",
    "first": "f30152798023f04347d57c94d47dfc1afb85a13e58c88220903d1b17e016bcfd",
    "last": "9fbfb6c1ce887c9bfa1845e0fcf258eb959ef56e6ae8886b521da5fee98d3d29",
    "fresh": "5a2bca6d7b6a05faa91d54fd11ae9eb9b4f6888991f2d5a610b00ab43cda734f",
}
GOLD = {
    "dev": "d815ad5da7db1a6e3f9b34396ee8e1e5930cfec0ca4719b8cd0a135ff7b1f8d9",
    "first": "f3d4dcd3d40f6dafcd99c087ba9a3fdbacd1eadfd5ae2bc25b96acfde3875505",
    "last": "01d02cf35c06c22b10d93eed16c3ddd99639c348cad8a6f3f091851beb2acfca",
    "fresh": "fef0e73da3d567170c833648a60c64cf0fa69d4c38b355126e93386787374183",
}
# Zero-based ATLAS rows of the two additional charts per development shard.
EXTRA = {1: (6, 7), 3: (4, 7), 11: (7, 10), 13: (4, 6), 14: (10, 14), 15: (4, 5)}
PANELS = {"dev": (0, 5, 7, 10, 12), "first": tuple(EXTRA), "last": (4, 6, 9, 17)}
# Level-zero Z dimensions where the final third is reserved.
DEPTH = {"PHerc0125": 20840, "PHerc0191": 18977, "PHerc0257": 18872,
         "PHerc0268": 14833, "PHerc0358": 14744, "PHerc0800": 24298,
         "PHerc0813": 16993, "PHerc0826": 16920, "PHerc1203": 18977,
         "PHerc1218": 23247, "PHerc1545": 20961}


def check(ok, label):
    if not ok:
        raise ValueError(f"Input mismatch: {label}")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def npy(a):
    buf = io.BytesIO()
    np.save(buf, a, allow_pickle=False)
    return sha(buf.getvalue())


def reference(path, digest=PLATEPLUS):
    data = Path(path).read_bytes()
    check(sha(data) == digest, path)
    return json.loads(data)


def charts(directory, shard, rows):
    import pyarrow.parquet as pq

    path = directory / f"train-{shard:05d}-of-00018.parquet"
    with path.open("rb") as f:
        check(hashlib.file_digest(f, "sha256").hexdigest() == SHARDS[shard], path)
    fields = ["id", "scroll", "scan", "voxel_um", "size_vx", "3DINK_PRIZE_ALLOWED", "area_cm2"]
    result = {}
    with pq.ParquetFile(path, pre_buffer=False) as pf:
        labels = pf.read(columns=fields, use_threads=False).to_pylist()
        batches = pf.iter_batches(batch_size=1, columns=list("xyz"), use_threads=False)
        for j, batch in enumerate(batches):
            if j not in rows:
                continue
            q = labels[j]
            check(q["3DINK_PRIZE_ALLOWED"] and q["area_cm2"] > .10, q["id"])
            axes = []
            for name in "xyz":
                v = batch.column(name)[0].values
                axes.append(v.flatten().to_numpy().reshape(len(v), -1))
            c = np.stack(axes, -1)
            check(c.dtype == np.float32 and [2*c.shape[1], 2*c.shape[0]] == q["size_vx"], q["id"])
            result[j] = q, c
            if len(result) == len(rows):
                break
    check(set(result) == set(rows), path)
    return result


def windows(c):
    for y in range(6, c.shape[0]-6, 13):
        for x in range(6, c.shape[1]-6, 13):
            g = c[y-6:y+7, x-6:x+7]
            if (g >= 0).all() and np.isfinite(g).all():
                yield y, x, g


Y, X = np.indices((13, 13)) - 6
R = np.maximum(abs(X), abs(Y))
MIXED = [(X == 0) & (Y == 0), Y == 0, (X >= -1) & (Y >= 0) & (Y <= 1),
         (X == 0) | (Y == 0), abs(X) + abs(Y) <= 2, (X <= -1) | (Y >= 1)]


def additional(q, c, row):
    ordered = sorted((sha(f"{q['id']}/{y}/{x}".encode()), y, x, g) for y, x, g in windows(c))
    check(len(ordered) >= 90, q["id"])
    for j, (_, y, x, g) in enumerate(ordered[:90]):
        if j < 60:
            shape, mask = ("3x3", R <= 1) if j < 30 else ("5x5", R <= 2)
        else:
            shape, mask = f"mixed{j%6}", (R <= 2) & MIXED[j%6]
        m = g.copy()
        m[mask] = -1
        yield dict(id=row, scroll=q["scroll"], chart=q["id"], um=q["voxel_um"],
                   y=y, x=x, shape=shape, n=int(mask.sum())), m, g


def candidates(q, c, key):
    for y, x, g in windows(c):
        r = 1 + (y//13 + x//13) % 2
        m = g.copy()
        m[R <= r] = -1
        v = m[R > r].astype(float)
        lo, hi = v.min(0), v.max(0)
        block = (lo // 128).astype(int)
        if (lo - 128*block < 6).any() or (hi - 128*block > 121).any():
            continue
        dx = m[1:-1, 2:] - m[1:-1, :-2]
        dy = m[2:, 1:-1] - m[:-2, 1:-1]
        normals = np.cross(dx, dy)[R[1:-1, 1:-1] >= 4].astype(float)
        lengths = np.linalg.norm(normals, axis=1)
        if lengths.min() < 1e-6:
            continue
        mean = (normals / lengths[:, None]).mean(0)
        # Axis reduction preserves the published last bit of the bend value.
        site = dict(y=y, x=x, r=r, bend=float(1 - np.linalg.norm(mean, axis=0)),
                    block="/".join(map(str, block[::-1])), chart=key, scroll=q["scroll"],
                    um=q["voxel_um"], scan=q["scan"].split(".com/")[1])
        yield site, lo, hi, m, g


def select(pool, records):
    freq = Counter(t[0]["block"] for t in pool)
    rank = {b: i for i, (b, _) in enumerate(freq.most_common())}
    keep = []
    for item in sorted(pool, key=lambda t: rank[t[0]["block"]]):
        site, lo, hi, _, _ = item
        if any(s["chart"] != site["chart"] and (a <= hi+2).all() and (lo <= b+2).all()
               for s, a, b, _, _ in keep):
            continue
        keep.append(item)
        if len(keep) == 100:
            break
    check(len(keep) >= 60 and len(records) == 60, "sites per papyrus")
    keep.sort(key=lambda t: t[0]["bend"])
    for band, group in enumerate(np.array_split(np.arange(len(keep)), 3)):
        for j, k in enumerate(np.linspace(group[0], group[-1], 20).round().astype(int)):
            site, _, _, m, g = keep[k]
            ref = records[band*20 + j]
            check((site["scroll"], site["um"], band, (2*site["r"]+1)**2) ==
                  (ref["scroll"], ref["um"], ref["band"], ref["n"]), "published row")
            yield dict(site, id=ref["id"], band=band, sha=npy(m)), m, g


def verify_sites(panels, pub, maps):
    sites = [s for part in PANELS for s, _, _ in panels[part]]
    for source in [pub, *maps.values()]:
        rows = [s for s in sites if s["chart"] + ".npy" in source["charts"]]
        rows.sort(key=lambda s: s["id"])
        check([s["id"] for s in rows] == list(range(1, len(rows)+1)), "site ids")
        payload = json.dumps(rows, sort_keys=True, indent=1, allow_nan=False) + "\n"
        lock = source["hashes"] if source is pub else source["lock"]
        check(sha(payload.encode()) == lock["sites.json"], "published sites")


def build(directory, pub, maps):
    train = {}
    for j, (q, c) in charts(directory, 2, range(15)).items():
        key = f"2-{j}"
        check(q["scroll"] == "PHerc0139" and (c >= 0).all() and np.isfinite(c).all(), key)
        check(npy(c) == TRAIN[key], key)
        train[key] = c
    records = defaultdict(list)
    for panel in ("heldout", "development"):
        for r in pub[panel]["rows"]:
            records[r["scroll"]].append(r)
    check(len(records) == 20 and "PHerc0139" not in records, "papyrus split")
    pins = {k: v for source in [pub, *maps.values()] for k, v in source["charts"].items()}
    panels = {k: [] for k in INPUTS}
    for part, indices in PANELS.items():
        for i in indices:
            ids = {int(k.split("-")[1].split(".")[0]) for k in pins if k.startswith(f"{i}-")}
            extra = EXTRA.get(i, ())
            pool, boxes = defaultdict(list), defaultdict(list)
            for j, (q, c) in charts(directory, i, ids.union(extra)).items():
                paper, key = q["scroll"], f"{i}-{j}"
                xyz = c[(c >= 0).all(axis=2)]
                lo, hi = xyz.min(0), xyz.max(0)
                check(paper in records and np.isfinite(hi).all(), key)
                if paper in DEPTH:
                    check(hi[2] < DEPTH[paper]*2/3, key)
                if j in ids:
                    check(npy(c) == pins.pop(key + ".npy"), key)
                    pool[paper].extend(candidates(q, c, key))
                else:
                    prior = boxes[paper]
                    check(len(prior) == 3 + extra.index(j), key)
                    for a, b, scan in prior:
                        check(q["scan"] == scan and np.maximum(lo-b, a-hi).max() >= 16, key)
                    panels["fresh"].extend(additional(q, c, j))
                boxes[paper].append((lo, hi, q["scan"]))
            for paper in sorted(pool):
                panels[part].extend(select(pool[paper], records[paper]))
    check(not pins, "unused charts")
    verify_sites(panels, pub, maps)
    return train, {k: pack(k, v) for k, v in panels.items()}


def pack(part, entries):
    sites, masked, truth = zip(*entries)
    x, g = np.stack(masked), np.stack(truth)
    check(sha(x.tobytes()) == INPUTS[part] and sha(g.tobytes()) == GOLD[part], part)
    rows = []
    for s in sites:
        if part == "fresh":
            rows.append(s)
        else:
            d = 2*s["r"]+1
            row = {k: s[k] for k in ("scroll", "um", "chart", "x", "y", "id", "band")}
            rows.append(dict(row, n=d*d, shape=f"{d}x{d}"))
    return rows, x, g


def main():
    parser = argparse.ArgumentParser(description="Repack local ATLAS charts for RIM")
    for flag in ("atlas", "plateplus", "inputs", "out"):
        parser.add_argument("--"+flag, required=True, type=Path)
    args = parser.parse_args()
    pub = reference(args.plateplus)
    maps = reference(args.inputs, CHARTS)
    train, panels = build(args.atlas, pub, maps)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "train.npz").open("xb") as f:
        np.savez_compressed(f, **train)
    for part, (rows, x, g) in panels.items():
        with (args.out / f"{part}.npz").open("xb") as f:
            np.savez_compressed(f, x=x, g=g)
        with (args.out / f"{part}.json").open("x", encoding="utf-8") as f:
            json.dump(rows, f, allow_nan=False)
        print(part, len(rows), int((x[..., 0] < 0).sum()))


if __name__ == "__main__":
    main()
