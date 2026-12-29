"""Fill isolated holes in a local VC3D TIFXYZ and write a separate surface.

The grid is [row, column, xyz] in native voxels. The metadata scale is
[samples per voxel along columns, samples per voxel along rows]. Neither
the coordinates nor the sampling grid are transformed. The engine expects
approximately 2 voxels between neighboring vertices. A rejected pitch or
zero repairs leaves the destination absent.
"""

import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import uuid

import numpy as np
from scipy import ndimage
import tifffile


_GRID_LIMIT = 8_388_608
_MASK_LIMIT = 33_554_432
_CHANNELS = ("x.tif", "y.tif", "z.tif")
_REQUIRED = {*_CHANNELS, "meta.json"}
_TAGS = {"attribution", "license", "name", "scroll_id", "volume_id"}
_FIELDS = _TAGS | {"type", "format", "uuid", "scale", "voxel_size_um",
                   "area_vx2", "area_cm2", "bbox"}


def _invalid(xyz):
    return ~np.isfinite(xyz).all(axis=2) | (xyz < 0).any(axis=2)


def _starts(span, length):
    # Keep [start, stop) in patch indices 4 through 8. Try centered first.
    options = range(max(0, span.stop - 9), min(length - 13, span.start - 4) + 1)
    return sorted(options, key=lambda a: abs(2 * a + 13 - span.start - span.stop))


def _window(labels, key, box):
    rows, cols = box
    for r in _starts(rows, labels.shape[0]):
        for c in _starts(cols, labels.shape[1]):
            view = np.s_[r:r + 13, c:c + 13]
            local = labels[view]
            if not ((local != 0) & (local != key)).any():
                return view
    return None


def repair_grid(xyz, predict=None, *, visibility=None, selection=None):
    """Return a float32 copy, a boolean grid of edits and component counts.

    Both optional grids are boolean. False visibility excludes vertices from
    context. Selection only narrows the set of whole gaps that can be filled.
    Finite nonnegative coordinates, even those hidden by a mask, are immutable.
    A predict(windows, missing) callback receives independent 13×13 windows,
    -1 at each gap, and a boolean batch mask. It returns matching float32 XYZ.
    """
    xyz = np.asarray(xyz)
    if (xyz.ndim != 3 or xyz.shape[-1] != 3 or xyz.dtype != np.float32
            or not 0 < xyz.size // 3 <= _GRID_LIMIT):
        raise ValueError(f"Expected float32 [rows, columns, 3], 1 to {_GRID_LIMIT} vertices")
    for grid in (visibility, selection):
        if grid is not None and (grid.shape != xyz.shape[:2] or grid.dtype != np.bool_):
            raise ValueError("Expected a matching boolean visibility or selection grid")

    # Label first, before selection. A selection cannot cut a small piece out
    # of a large or edge-connected hole. Diagonal contact counts as connected.
    missing = _invalid(xyz)
    unavailable = missing if visibility is None else missing | ~visibility
    labels, count = ndimage.label(unavailable, structure=np.ones((3, 3), bool))
    if count > 100_000:
        raise ValueError("Too many disconnected gaps for one repair")
    output = xyz.copy()
    filled = np.zeros(xyz.shape[:2], dtype=bool)
    report = dict(components=count, too_large_or_edge=0, excluded=0, no_context=0,
                  rejected=0, repaired_components=0, repaired_vertices=0)
    pending = []

    def apply_batch():
        nonlocal predict
        if predict is None:
            from .engine import repair_windows
            predict = repair_windows
        windows = np.stack([xyz[where] for where in pending])
        masks = np.stack([labels[where] != 0 for where in pending])
        windows[masks] = -1
        try:
            proposed = np.asarray(predict(windows, masks.copy()))
        except ValueError as exc:
            # A pitch refusal stops the entire operation. Give the operator a
            # precise location to exclude before another run with --mask.
            if "Expected ~2 native voxels" in str(exc):
                rim = windows.astype(float)
                rim[masks] = np.nan
                steps = [np.nanmedian(np.linalg.norm(np.diff(rim, axis=a), axis=-1),
                                      axis=(1, 2)) for a in (1, 2)]
                for j, (dr, dc) in enumerate(zip(*steps)):
                    if not (1.4 <= dr <= 2.8 and 1.4 <= dc <= 2.8):
                        top, left = np.argwhere(masks[j]).min(axis=0)
                        row, col = pending[j]
                        raise ValueError(
                            f"{exc}. Gap bounding box starts at row {row.start + top}, "
                            f"column {col.start + left} (zero based). Measured spacings "
                            f"are {dr:.3f}, {dc:.3f} voxels. Exclude this gap with --mask."
                        ) from exc
            raise
        if proposed.shape != windows.shape or proposed.dtype != np.float32:
            raise ValueError("Predictor must return float32 XYZ matching the input batch")
        for where, mask, prediction in zip(pending, masks, proposed):
            points = prediction[mask]
            if not np.isfinite(points).all() or (points < 0).any():
                report["rejected"] += 1
                continue
            # Only copy predictions at this component, never its context.
            output[where][mask] = points
            filled[where][mask] = True
            report["repaired_components"] += 1
            report["repaired_vertices"] += len(points)
        pending.clear()

    for key, box in enumerate(ndimage.find_objects(labels, max_label=count), 1):
        if any(s.stop - s.start > 5 or s.start == 0 or s.stop == length
               for s, length in zip(box, labels.shape)):
            report["too_large_or_edge"] += 1
            continue
        member = labels[box] == key
        if (not missing[box][member].all()
                or (selection is not None and not selection[box][member].all())):
            report["excluded"] += 1
            continue
        where = _window(labels, key, box)
        if where is None:
            report["no_context"] += 1
            continue
        pending.append(where)
        if len(pending) == 128:
            apply_batch()
    if pending:
        apply_batch()
    return output, filled, report


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate metadata field")
    return result


def _positive(value):
    return (type(value) in (float, int)
            and float(np.finfo("f").tiny) <= value <= float(np.finfo("f").max))


def _metadata(path):
    if path.stat().st_size > 65536:
        raise ValueError("Oversized metadata")
    meta = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    # Python's JSON parser also accepts NaN and infinities by default.
    json.dumps(meta, allow_nan=False)
    if (not isinstance(meta, dict) or meta.get("type", "seg") != "seg"
            or meta.get("format", "tifxyz") != "tifxyz"):
        raise ValueError("Expected TIFXYZ segmentation metadata")
    extra = meta.keys() - _FIELDS
    if extra:
        raise ValueError(f"Unsupported metadata fields {sorted(extra)}")
    for tag in meta.keys() & (_TAGS | {"uuid"}):
        if type(meta[tag]) not in (str, int):
            raise ValueError(f"Unsupported metadata value for {tag}")
    scale = meta.get("scale")
    if not isinstance(scale, list) or len(scale) != 2 or not all(map(_positive, scale)):
        raise ValueError("Expected positive finite scale in column, row order")
    if ("voxel_size_um" in meta or "area_cm2" in meta) and not _positive(meta.get("voxel_size_um")):
        raise ValueError("Physical area requires a positive finite voxel_size_um")
    return meta


def _plane(path, *, mask=False):
    if not path.is_file() or path.stat().st_size > 128 * 1024 * 1024:
        raise ValueError(f"Expected a regular TIFF up to 128 MiB at {path}")
    with tifffile.TiffFile(path) as src:
        pages = iter(src.pages)
        page = next(pages, None)
        if (page is None or next(pages, None) is not None or page.subifds
                or len(page.shape) != 2 or page.samplesperpixel != 1
                or page.tags.valueof("Orientation", 1) != 1):
            raise ValueError(f"Expected one top-left scalar TIFF plane at {path}")
        limit = _MASK_LIMIT if mask else _GRID_LIMIT
        if not 0 < math.prod(page.shape) <= limit or page.tilewidth * page.tilelength > limit:
            raise ValueError(f"Oversized or empty TIFF at {path}")
        if mask and page.dtype not in (np.uint8, np.bool_):
            raise ValueError(f"Expected a uint8 or boolean mask at {path}")
        if not mask and page.dtype != np.float32:
            raise ValueError(f"Expected float32 coordinates at {path}")
        return page.asarray(maxworkers=1)


def _geometry(xyz, valid):
    bounds = [op(xyz, axis=(0, 1), where=valid[..., None], initial=seed).tolist()
              for op, seed in ((np.min, np.inf), (np.max, -np.inf))]
    # VC3D quad areas use the NW to SE diagonal. Process a strip at a time.
    area = 0.0
    step = max(1, 65536 // xyz.shape[1])
    for row in range(0, len(valid) - 1, step):
        strip = slice(row, row + step + 1)
        v = valid[strip]
        whole = v[1:, 1:] & v[:-1, 1:] & v[1:, :-1] & v[:-1, :-1]
        p = xyz[strip]
        a = p[:-1, :-1][whole].astype("d")
        d = p[1:, 1:][whole] - a
        for side in (p[1:, :-1], p[:-1, 1:]):
            normals = np.cross(d, side[whole] - a)
            area += float(np.linalg.norm(normals, axis=-1).sum()) * 0.5
    return bounds, area


def _publish(stage, dest):
    if os.path.lexists(dest):
        raise FileExistsError(dest)
    if os.name == "nt":
        stage.rename(dest)  # Windows rename already fails on existing paths.
        return
    # A plain POSIX rename can replace an empty directory racing publication.
    lib = ctypes.CDLL(None, use_errno=True)
    paths = os.fsencode(stage), os.fsencode(dest)
    if sys.platform == "linux" and hasattr(lib, "renameat2"):
        status = lib.renameat2(-100, paths[0], -100, paths[1], 1)  # RENAME_NOREPLACE
    elif sys.platform == "darwin" and hasattr(lib, "renamex_np"):
        status = lib.renamex_np(*paths, 4)  # RENAME_EXCL
    else:
        raise OSError("Atomic rename without replacement is unavailable")
    if status:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), dest)


def repair_tifxyz(source, destination, *, mask=None, predict=None):
    """Stage, verify and publish a new TIFXYZ. A zero-edit run writes nothing.

    The source contains meta.json, x/y/z.tif (float32) and optionally mask.tif
    (uint8 or binary, at integer multiples of the grid resolution). The optional
    mask argument is a separate grid-sized selection TIFF. Limits are 8,388,608
    coordinates per plane and 33,554,432 mask pixels.
    """
    src, dest = Path(source).resolve(strict=True), Path(destination)
    # Resolve the parent once, before mkdir, so a path like source/tmp/../../out
    # cannot create an intermediate directory inside the source.
    if not dest.name or dest.name == "..":
        raise ValueError("Choose a new directory outside the source")
    dest = dest.parent.resolve() / dest.name
    if os.path.lexists(dest):
        raise FileExistsError(dest)
    if src in dest.parents:
        raise ValueError("Choose a new directory outside the source")
    files = set()
    for entry in src.iterdir():
        if entry.is_symlink() or not entry.is_file() or entry.name not in _REQUIRED | {"mask.tif"}:
            raise ValueError(f"Unsupported sidecar or nonregular file {entry.name}")
        files.add(entry.name)
    if not _REQUIRED <= files:
        raise ValueError(f"Missing files {sorted(_REQUIRED - files)}")
    meta = _metadata(src / "meta.json")
    for index, name in enumerate(_CHANNELS):
        plane = _plane(src / name)
        if index == 0:
            shape = plane.shape
            xyz = np.empty((*shape, 3), np.float32)
        elif plane.shape != shape:
            raise ValueError("Coordinate dimensions differ")
        xyz[..., index] = plane
        del plane

    selection = None
    if mask is not None:
        selection = _plane(Path(mask), mask=True) != 0
        if selection.shape != shape:
            raise ValueError("Selection mask must match the coordinate grid")
    visibility = None
    if "mask.tif" in files:
        pixels = _plane(src / "mask.tif", mask=True)
        h, w = shape
        if pixels.shape[0] % h or pixels.shape[1] % w:
            raise ValueError("Source mask must use integer multiples of the coordinate grid")
        blocks = pixels.reshape(h, pixels.shape[0] // h, w, pixels.shape[1] // w)
        visibility = blocks.all(axis=(1, 3))
        # Mixed blocks can encode a hand-painted boundary. Leave them alone.
        uniform = visibility | ~blocks.any(axis=(1, 3))
        selection = uniform if selection is None else selection & uniform

    out, filled, report = repair_grid(xyz, predict, visibility=visibility, selection=selection)
    if not filled.any():
        raise ValueError(f"No eligible repairs. No output written. {report}")
    del xyz
    valid = ~_invalid(out)
    if visibility is None:
        pixels = valid.astype("u1") * 255
    else:
        valid &= visibility | filled
        change = filled & ~visibility
        blocks.transpose(0, 2, 1, 3)[change] = 1 if pixels.max() <= 1 else 255
    bounds, area = _geometry(out, valid)
    meta.update(type="seg", format="tifxyz", uuid=str(uuid.uuid4()), bbox=bounds, area_vx2=area)
    if "voxel_size_um" in meta:
        meta["area_cm2"] = area * (meta["voxel_size_um"] / 10000) ** 2
    document = json.dumps(meta, allow_nan=False, indent=2) + "\n"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".repair28-") as root:
        stage = Path(root) / "surface"
        stage.mkdir()
        for i, name in enumerate((*_CHANNELS, "mask.tif")):
            data = pixels if i == 3 else np.ascontiguousarray(out[..., i])
            tifffile.imwrite(stage / name, data, metadata=None, photometric="minisblack",
                             rowsperstrip=data.shape[0], byteorder="<")
            check = _plane(stage / name, mask=i == 3)
            if check.dtype != data.dtype or not np.array_equal(check.view("u1"), data.view("u1")):
                raise OSError(f"Staged {name} failed bitwise verification")
            del check, data
        (stage / "meta.json").write_text(document, encoding="utf-8")
        if _metadata(stage / "meta.json") != meta:
            raise OSError("Staged metadata failed verification")
        _publish(stage, dest)
    return dict(report, output=str(dest), uuid=meta["uuid"], scale=meta["scale"])


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog=f"python -m {__package__}" if __package__ else None, description=__doc__)
    parser.add_argument("source", type=Path, help="VC3D float32 TIFXYZ directory")
    parser.add_argument("destination", type=Path, help="new directory outside the source")
    parser.add_argument("--mask", type=Path, help="optional grid-sized uint8 or binary TIFF. "
                        "Nonzero pixels must select whole gaps. Defaults to all isolated gaps up to 5×5.")
    args = parser.parse_args(argv)
    try:
        result = repair_tifxyz(args.source, args.destination, mask=args.mask)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
