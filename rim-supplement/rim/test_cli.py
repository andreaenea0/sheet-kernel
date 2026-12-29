"""Synthetic CPU-only tests for the TIFXYZ adapter."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from . import cli


def _surface(h=25, w=47):
    row, col = np.indices((h, w), dtype="f4")
    xyz = np.stack((2 * col, 2 * row + 100, np.full_like(row, 77)), axis=2)
    xyz[0, 0, 0] = -0.0
    return xyz


def _plane_predict(windows, gaps):
    assert windows.dtype == np.float32
    assert windows.shape == (*gaps.shape, 3) and gaps.shape[1:] == (13, 13)
    assert np.all(windows[gaps] == -1) and np.all(windows[~gaps] >= 0)
    batch, row, col = np.where(gaps)
    assert np.all((row >= 4) & (row <= 8) & (col >= 4) & (col <= 8))
    origin = windows[batch, 0, 0]
    # Deliberately corrupt the predictor's local copy of the visible coordinates.
    windows.fill(np.nan)
    windows[gaps] = origin + np.column_stack((2 * col, 2 * row, col * 0))
    return windows


class GridTests(unittest.TestCase):
    def test_isolated_whole_components(self):
        grid = _surface()
        grid[4:9, 4:9] = -1
        grid[14, 33] = (2, np.nan, 3)
        grid[15, 34] = (1, 0, -2)
        original = grid.copy()
        out, changed, report = cli.repair_grid(grid, _plane_predict)
        self.assertEqual(report["repaired_components"], 2)
        self.assertEqual(report["repaired_vertices"], 27)
        self.assertEqual(changed.sum(), 27)
        self.assertEqual(out.tobytes(), _surface().tobytes())
        self.assertEqual(grid.tobytes(), original.tobytes())

    def test_no_boundary_large_partial_or_crowded_holes(self):
        grid = _surface()
        grid[np.arange(9), np.arange(9)] = -1
        grid[11, 14:20] = -1
        grid[13, 27:29] = -1
        grid[10, 39] = grid[12, 39] = -1
        grid[-2, 20] = -1
        selected = np.ones(grid.shape[:2], bool)
        selected[13, 28] = selected[11, 14] = False
        out, changed, report = cli.repair_grid(grid, self.fail, selection=selected)
        self.assertFalse(changed.any())
        self.assertEqual(report["too_large_or_edge"], 2)
        self.assertEqual(report["excluded"], 1)
        self.assertEqual(report["no_context"], 3)
        self.assertEqual(out.tobytes(), grid.tobytes())

    def test_bad_prediction_excludes_whole_component(self):
        def faulty(windows, gaps):
            output = _plane_predict(windows, gaps)
            output[0, 6, 6] = np.inf
            return output

        grid = _surface()
        grid[8, 8:11] = grid[15, 30] = -1
        out, changed, report = cli.repair_grid(grid, faulty)
        self.assertEqual(report["rejected"], 1)
        self.assertTrue(np.all(out[8, 8:11] == -1))
        self.assertTrue(changed[15, 30])
        self.assertEqual(changed.sum(), 1)


class DirectoryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src, self.dest = self.root / "source.tifxyz", self.root / "new.tifxyz"
        self.src.mkdir()
        self.meta = {"type": "seg", "format": "tifxyz", "scale": [0.5, 0.5],
                     "uuid": "old", "voxel_size_um": 8, "area_vx2": 1, "area_cm2": 9,
                     "bbox": [[0, 0, 0], [1, 1, 1]], "scroll_id": "test"}
        self.xyz = _surface()
        self.xyz[8:10, 10:13] = -1
        self.write_source()

    def write_source(self):
        (self.src / "meta.json").write_text(json.dumps(self.meta))
        for i, axis in enumerate("xyz"):
            tifffile.imwrite(self.src / f"{axis}.tif", self.xyz[..., i])

    def run_repair(self, **kwargs):
        return cli.repair_tifxyz(self.src, self.dest, predict=_plane_predict, **kwargs)

    def read_xyz(self):
        return np.stack([tifffile.imread(self.dest / f"{axis}.tif") for axis in "xyz"], axis=-1)

    def test_roundtrip_area_scale_identity_and_source_immutability(self):
        # Unequal scale entries exercise order preservation independent of the model.
        self.meta["scale"] = [0.5, 0.25]
        self.write_source()
        before = {p.name: p.read_bytes() for p in self.src.iterdir()}
        report = self.run_repair()
        self.assertEqual(report["repaired_vertices"], 6)
        self.assertEqual(self.read_xyz().tobytes(), _surface().tobytes())
        self.assertTrue(tifffile.imread(self.dest / "mask.tif").all())
        info = json.loads((self.dest / "meta.json").read_text())
        self.assertEqual(info["scale"], [0.5, 0.25])
        self.assertEqual(info["bbox"], [[0, 100, 77], [92, 148, 77]])
        self.assertEqual(info["area_vx2"], 24 * 46 * 4)
        self.assertAlmostEqual(info["area_cm2"], 24 * 46 * 4 * (8 / 10000) ** 2)
        self.assertNotEqual(info["uuid"], self.meta["uuid"])
        self.assertEqual(info["scroll_id"], "test")
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.src.iterdir()})

    def test_fine_source_mask_retains_exclusions_and_raw_invalid_bits(self):
        pixels = np.full((50, 141), 255, np.uint8)
        pixels[16:20, 30:39] = 0  # Invalid XYZ, whole blocks can be repaired.
        pixels[30:32, 90:93] = 0  # Finite XYZ deliberately hidden.
        pixels[32, 120] = 0  # Mixed block at a second coordinate gap.
        self.xyz.view("u4")[16, 40, 0] = 0x7FC12345
        self.write_source()
        tifffile.imwrite(self.src / "mask.tif", pixels)
        self.run_repair()
        pixels[16:20, 30:39] = 255
        np.testing.assert_array_equal(tifffile.imread(self.dest / "mask.tif"), pixels)
        self.xyz[8:10, 10:13] = _surface()[8:10, 10:13]
        self.assertEqual(self.read_xyz().tobytes(), self.xyz.tobytes())

    def test_selection_and_zero_edits(self):
        mask = self.root / "selection.tif"
        selection = np.zeros(self.xyz.shape[:2], np.uint8)
        selection[8, 10] = 255
        tifffile.imwrite(mask, selection)
        with self.assertRaisesRegex(ValueError, "No eligible"):
            self.run_repair(mask=mask)
        self.assertFalse(self.dest.exists())
        selection[8:10, 10:13] = 255
        tifffile.imwrite(mask, selection)
        self.assertEqual(self.run_repair(mask=mask)["repaired_vertices"], 6)

    def test_refuse_unsafe_inputs_pre_decode(self):
        for extra in ({"scale": [True, 1]}, {"scale": [0, 1]}, {"format": "other"},
                      {"normals": "stale.tif"}, {"voxel_size_um": None}, {"area_vx2": np.inf}):
            (self.src / "meta.json").write_text(json.dumps(self.meta | extra))
            with self.assertRaises(ValueError):
                self.run_repair()
        self.write_source()
        with patch.object(cli, "_GRID_LIMIT", 4), self.assertRaisesRegex(ValueError, "Oversized"):
            self.run_repair()
        (self.src / "normals.tif").touch()
        with self.assertRaisesRegex(ValueError, "sidecar"):
            self.run_repair()
        self.assertFalse(self.dest.exists())

    def test_no_overwrites_or_nested_output(self):
        with self.assertRaises(ValueError):
            cli.repair_tifxyz(self.src, self.src / "child", predict=_plane_predict)
        self.dest.mkdir()
        with self.assertRaises(FileExistsError):
            self.run_repair()
        bad = self.root / "dangling"
        bad.symlink_to(self.root / "missing")
        with self.assertRaises(FileExistsError):
            cli.repair_tifxyz(self.src, bad, predict=_plane_predict)
        self.assertTrue(bad.is_symlink())

    def test_racing_empty_directory_is_not_replaced(self):
        exists = cli.os.path.lexists
        checks = 0

        def race(path):
            nonlocal checks
            found = exists(path)
            if Path(path) == self.dest:
                checks += 1
                if checks == 2:
                    self.dest.mkdir()
            return found

        with patch.object(cli.os.path, "lexists", race), self.assertRaises(FileExistsError):
            self.run_repair()
        self.assertEqual(list(self.dest.iterdir()), [])

    def test_unsupported_rim_aborts_publication(self):
        def reject(*args):
            raise ValueError("unsupported pitch")

        with self.assertRaisesRegex(ValueError, "unsupported pitch"):
            cli.repair_tifxyz(self.src, self.dest, predict=reject)
        self.assertEqual(list(self.root.iterdir()), [self.src])

    def test_coarse_grid_points_to_gap_without_writing(self):
        self.xyz[:, :, :2] *= 10
        self.write_source()
        with self.assertRaisesRegex(ValueError, "row 8, column 10.*--mask"):
            cli.repair_tifxyz(self.src, self.dest)
        self.assertEqual(list(self.root.iterdir()), [self.src])

    def test_cpu_model_masks_only_missing_vertices(self):
        report = cli.repair_tifxyz(self.src, self.dest)
        self.assertEqual(report["repaired_vertices"], 6)
        out = self.read_xyz()
        original = (self.xyz >= 0).all(axis=2)
        self.assertEqual(out[original].tobytes(), self.xyz[original].tobytes())
        self.assertTrue(np.isfinite(out).all() and (out >= 0).all())

    def test_bitwise_check_catches_negative_zero_loss(self):
        write = tifffile.imwrite

        def corrupt(path, data, **kwargs):
            data = data.copy()
            data[0, 0] = 0
            write(path, data, **kwargs)

        with patch.object(tifffile, "imwrite", corrupt), self.assertRaisesRegex(OSError, "bitwise"):
            self.run_repair()
        self.assertEqual(list(self.root.iterdir()), [self.src])


if __name__ == "__main__":
    unittest.main()
