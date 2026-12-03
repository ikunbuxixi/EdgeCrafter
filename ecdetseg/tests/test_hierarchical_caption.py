"""Unit tests for hierarchical caption fallback and visualization paths."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import hierarchy.py without pulling in the torch-dependent package.
import importlib.util

_hier_spec = importlib.util.spec_from_file_location(
    "hierarchy", ROOT / "engine" / "edgecrafter" / "hierarchy.py"
)
_hier = importlib.util.module_from_spec(_hier_spec)
_hier_spec.loader.exec_module(_hier)
format_hierarchical_caption = _hier.format_hierarchical_caption
extract_fallback_species = _hier.extract_fallback_species
display_names_from_yaml_cfg = _hier.display_names_from_yaml_cfg

_vis_spec = importlib.util.spec_from_file_location(
    "vis_paths", ROOT / "tools" / "inference" / "vis_paths.py"
)
_vis = importlib.util.module_from_spec(_vis_spec)
_vis_spec.loader.exec_module(_vis)
assert_output_outside_input = _vis.assert_output_outside_input
collect_image_paths = _vis.collect_image_paths
require_output_for_directory = _vis.require_output_for_directory
resolve_image_output_path = _vis.resolve_image_output_path
resolve_video_output_path = _vis.resolve_video_output_path


class CaptionFallbackTests(unittest.TestCase):
    def test_other_falls_back_to_beast_only(self):
        text = format_hierarchical_caption(
            "兽",
            0.91,
            "其他",
            0.99,
            leaf_classes=["人"],
            fallback_species=["其他"],
        )
        self.assertEqual(text, "兽 0.91")
        self.assertNotIn("其他", text)
        self.assertNotIn("/", text)

    def test_person_leaf_shows_only_person(self):
        text = format_hierarchical_caption(
            "人",
            0.88,
            "人",
            0.87,
            leaf_classes=["人"],
            fallback_species=["其他"],
        )
        self.assertEqual(text, "人 0.88")
        self.assertNotIn("/", text)

    def test_normal_bird_shows_coarse_and_species(self):
        text = format_hierarchical_caption(
            "鸟",
            0.93,
            "白鹭 Egretta garzetta",
            0.81,
            leaf_classes=["人"],
            fallback_species=["其他"],
        )
        self.assertEqual(text, "鸟 0.93 / 白鹭 Egretta garzetta 0.81")

    def test_normal_beast_shows_coarse_and_species(self):
        text = format_hierarchical_caption(
            "兽",
            0.90,
            "野猪 Sus scrofa",
            0.85,
            leaf_classes=["人"],
            fallback_species=["其他"],
        )
        self.assertEqual(text, "兽 0.90 / 野猪 Sus scrofa 0.85")

    def test_no_hierarchy_config_keeps_dual_format(self):
        text = format_hierarchical_caption("兽", 0.90, "野猪 Sus scrofa", 0.85)
        self.assertEqual(text, "兽 0.90 / 野猪 Sus scrofa 0.85")

    def test_extract_fallback_from_group_map(self):
        names = extract_fallback_species({"leaf_classes": ["人"], "fallback_species": ["其他"], "map": {}})
        self.assertEqual(names, ["其他"])
        names = extract_fallback_species({"unknown_species": ["其他"]})
        self.assertEqual(names, ["其他"])
        self.assertEqual(extract_fallback_species({"map": {}}), [])

    def test_yaml_without_hierarchy_returns_empty_official_path(self):
        species, family, leaves, fallback = display_names_from_yaml_cfg({})
        self.assertEqual(species, {})
        self.assertEqual(family, {})
        self.assertEqual(leaves, ())
        self.assertEqual(fallback, ())


class VisPathTests(unittest.TestCase):
    def test_folder_preserves_relative_path_and_original_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "in" / "cam1" / "a.jpg"
            out = resolve_image_output_path(src, root / "out", input_root=root / "in")
            self.assertEqual(out, root / "out" / "cam1" / "a.jpg")

    def test_single_image_default_suffix(self):
        src = Path("/tmp/photo.jpg")
        out = resolve_image_output_path(src, None, default_suffix="_torch_inference")
        self.assertEqual(out.name, "photo_torch_inference.jpg")

    def test_single_image_output_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "vis"
            out_dir.mkdir()
            src = Path(tmp) / "a.png"
            out = resolve_image_output_path(src, out_dir)
            self.assertEqual(out, out_dir / "a.png")

    def test_single_image_output_file(self):
        dest = Path("/tmp/vis/result.jpg")
        src = Path("/tmp/a.jpg")
        out = resolve_image_output_path(src, dest)
        self.assertEqual(out, dest)

    def test_video_output_directory_keeps_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "vis"
            out_dir.mkdir()
            src = Path(tmp) / "clip.mp4"
            out = resolve_video_output_path(src, out_dir, default_suffix="_onnx_inference")
            self.assertEqual(out, out_dir / "clip.mp4")

    def test_collect_images_recursively(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sub").mkdir()
            (root / "a.jpg").write_bytes(b"")
            (root / "sub" / "b.png").write_bytes(b"")
            (root / "notes.txt").write_bytes(b"")
            paths = collect_image_paths(root)
            self.assertEqual([p.relative_to(root).as_posix() for p in paths], ["a.jpg", "sub/b.png"])

    def test_reject_output_inside_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            inp = Path(tmp) / "in"
            inp.mkdir()
            with self.assertRaises(ValueError):
                assert_output_outside_input(inp, inp)
            with self.assertRaises(ValueError):
                assert_output_outside_input(inp, inp / "vis")

    def test_folder_requires_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            inp = Path(tmp)
            with self.assertRaises(ValueError):
                require_output_for_directory(inp, None)


if __name__ == "__main__":
    unittest.main()
