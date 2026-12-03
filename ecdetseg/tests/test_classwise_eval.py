"""Unit tests for safe class-wise AP logging after official or hierarchical eval."""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "classwise_eval", ROOT / "engine" / "solver" / "classwise_eval.py"
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
classwise_heading = _mod.classwise_heading
format_classwise_table = _mod.format_classwise_table
get_precision = _mod.get_precision
iter_classwise_sources = _mod.iter_classwise_sources


def _precision(num_classes: int, fill: float = 0.5) -> np.ndarray:
    # pycocotools shape: [T, R, K, A, M]
    return np.full((10, 101, num_classes, 4, 3), fill, dtype=np.float64)


class _COCOevalLike:
    def __init__(self, ev=None):
        self.eval = {} if ev is None else ev


class _Evaluator:
    def __init__(self, labels=None, coco_eval=None):
        self.labels = labels
        self.coco_eval = coco_eval if coco_eval is not None else {}
        self.iou_types = ("bbox",)


class ClasswisePrecisionTests(unittest.TestCase):
    def test_get_precision_present(self):
        arr = _precision(2)
        self.assertIs(get_precision(_COCOevalLike({"precision": arr})), arr)

    def test_get_precision_missing_key(self):
        self.assertIsNone(get_precision(_COCOevalLike({})))

    def test_get_precision_empty_eval(self):
        self.assertIsNone(get_precision(_COCOevalLike()))

    def test_get_precision_eval_not_dict(self):
        obj = types.SimpleNamespace(eval=None)
        self.assertIsNone(get_precision(obj))

    def test_official_table_with_precision(self):
        coco_eval = {"bbox": _COCOevalLike({"precision": _precision(2, 0.4)})}
        formatted = format_classwise_table(["cat", "dog"], coco_eval, ["bbox"])
        self.assertIsNotNone(formatted)
        headers, rows = formatted
        self.assertEqual(headers, ["class", "bbox-AP", "bbox-AP50"])
        self.assertEqual(rows[0][0], "cat")
        self.assertEqual(rows[1][0], "dog")
        self.assertEqual(rows[0][1], "40.00")
        self.assertEqual(rows[0][2], "40.00")

    def test_official_table_without_precision_returns_none(self):
        coco_eval = {"bbox": _COCOevalLike({})}
        self.assertIsNone(format_classwise_table(["cat"], coco_eval, ["bbox"]))

    def test_missing_iou_type_returns_none(self):
        self.assertIsNone(format_classwise_table(["cat"], {}, ["bbox"]))

    def test_official_source_is_single_untitled(self):
        ev = _Evaluator(labels=["cat"], coco_eval={"bbox": _COCOevalLike({"precision": _precision(1)})})
        sources = list(iter_classwise_sources(ev))
        self.assertEqual(len(sources), 1)
        title, labels, coco_eval = sources[0]
        self.assertIsNone(title)
        self.assertEqual(list(labels), ["cat"])
        self.assertIn("bbox", coco_eval)
        formatted = format_classwise_table(labels, coco_eval, ["bbox"])
        self.assertIsNotNone(formatted)
        self.assertEqual(classwise_heading(title), "Class-wise Evaluation Metrics")

    def test_official_source_skips_when_labels_none(self):
        ev = _Evaluator(labels=None, coco_eval={"bbox": _COCOevalLike({"precision": _precision(1)})})
        title, labels, _ = next(iter_classwise_sources(ev))
        self.assertIsNone(title)
        self.assertIsNone(labels)

    def test_hierarchical_sources_species_and_family(self):
        species = _Evaluator(
            labels=["鹭", "野猪"],
            coco_eval={"bbox": _COCOevalLike({"precision": _precision(2, 0.1)})},
        )
        family = _Evaluator(
            labels=["鸟", "兽", "人"],
            coco_eval={"bbox": _COCOevalLike({"precision": _precision(3, 0.8)})},
        )
        ev = types.SimpleNamespace(
            labels=["鹭", "野猪"],
            coco_eval=species.coco_eval,
            iou_types=("bbox",),
            species_evaluator=species,
            family_evaluator=family,
        )
        sources = list(iter_classwise_sources(ev))
        self.assertEqual([s[0] for s in sources], ["Species-level", "Family-level"])
        species_table = format_classwise_table(sources[0][1], sources[0][2], ["bbox"])
        family_table = format_classwise_table(sources[1][1], sources[1][2], ["bbox"])
        self.assertEqual(species_table[1][0][1], "10.00")
        self.assertEqual(family_table[1][0][0], "鸟")
        self.assertEqual(family_table[1][0][1], "80.00")
        self.assertEqual(classwise_heading("Species-level"), "Class-wise Evaluation Metrics (Species-level)")

    def test_hierarchical_missing_precision_skips_safely(self):
        species = _Evaluator(labels=["鹭"], coco_eval={"bbox": _COCOevalLike({})})
        family = _Evaluator(labels=["鸟"], coco_eval={"bbox": _COCOevalLike({})})
        ev = types.SimpleNamespace(species_evaluator=species, family_evaluator=family)
        for title, labels, coco_eval in iter_classwise_sources(ev):
            self.assertIsNone(format_classwise_table(labels, coco_eval, ["bbox"]))

    def test_stale_alias_vs_live_property_after_cleanup(self):
        """Reproduces the training crash: cleanup replaces the inner dict."""

        class Inner:
            def __init__(self):
                self.coco_eval = {"bbox": _COCOevalLike({})}
                self.labels = ["鹭"]

            def cleanup(self):
                self.coco_eval = {"bbox": _COCOevalLike({"precision": _precision(1, 0.2)})}

        class Hierarchical:
            def __init__(self):
                self.species_evaluator = Inner()
                self.family_evaluator = Inner()
                # Old buggy one-time alias:
                self._stale = self.species_evaluator.coco_eval

            @property
            def coco_eval(self):
                return self.species_evaluator.coco_eval

            def cleanup(self):
                self.species_evaluator.cleanup()
                self.family_evaluator.cleanup()

        ev = Hierarchical()
        stale = ev._stale
        ev.cleanup()
        self.assertIsNot(ev.coco_eval, stale)
        self.assertIs(ev.coco_eval, ev.species_evaluator.coco_eval)
        self.assertIsNone(get_precision(stale["bbox"]))
        with self.assertRaises(KeyError):
            _ = stale["bbox"].eval["precision"]
        self.assertIsNotNone(get_precision(ev.coco_eval["bbox"]))
        formatted = format_classwise_table(ev.species_evaluator.labels, ev.coco_eval, ["bbox"])
        self.assertIsNotNone(formatted)
        self.assertEqual(formatted[1][0][1], "20.00")


class HierarchicalCleanupRebindTests(unittest.TestCase):
    def test_real_cleanup_rebinds_coco_eval_property(self):
        # Load hierarchy_eval without importing the torch-heavy package.
        engine_dir = ROOT / "engine"
        package_stubs = {
            "engine": types.ModuleType("engine"),
            "engine.core": types.ModuleType("engine.core"),
            "engine.data": types.ModuleType("engine.data"),
            "engine.data.dataset": types.ModuleType("engine.data.dataset"),
            "engine.edgecrafter": types.ModuleType("engine.edgecrafter"),
            "engine.edgecrafter.hierarchy": types.ModuleType("engine.edgecrafter.hierarchy"),
        }
        package_stubs["engine"].__path__ = [str(engine_dir)]
        package_stubs["engine.core"].register = lambda *a, **k: (lambda cls: cls)
        package_stubs["engine.edgecrafter.hierarchy"].Hierarchy = object

        class FakeCOCOeval:
            def __init__(self, *a, **k):
                self.eval = {}

        class FakeCocoEvaluator:
            def __init__(self, coco_gt=None, iou_types=("bbox",), verbose=False):
                self.iou_types = list(iou_types)
                self.coco_gt = coco_gt
                self.coco_eval = {t: FakeCOCOeval() for t in self.iou_types}
                self.labels = None

            def cleanup(self):
                self.coco_eval = {t: FakeCOCOeval() for t in self.iou_types}

        package_stubs["engine.data.dataset.coco_eval"] = types.ModuleType("engine.data.dataset.coco_eval")
        package_stubs["engine.data.dataset.coco_eval"].CocoEvaluator = FakeCocoEvaluator

        saved = {name: sys.modules.get(name) for name in package_stubs}
        try:
            sys.modules.update(package_stubs)
            hier_spec = importlib.util.spec_from_file_location(
                "engine.data.dataset.hierarchy_eval",
                ROOT / "engine" / "data" / "dataset" / "hierarchy_eval.py",
            )
            hier_mod = importlib.util.module_from_spec(hier_spec)
            sys.modules["engine.data.dataset.hierarchy_eval"] = hier_mod
            hier_spec.loader.exec_module(hier_mod)

            ev = hier_mod.HierarchicalCocoEvaluator.__new__(hier_mod.HierarchicalCocoEvaluator)
            ev.species_evaluator = FakeCocoEvaluator()
            ev.family_evaluator = FakeCocoEvaluator()
            ev.species_evaluator.coco_eval["bbox"].eval = {}
            before = ev.coco_eval
            ev.cleanup()
            self.assertIsNot(ev.coco_eval, before)
            self.assertIs(ev.coco_eval, ev.species_evaluator.coco_eval)
            self.assertIsNone(get_precision(before["bbox"]))
            # After cleanup the live map exists but has empty eval until accumulate().
            self.assertIsNone(get_precision(ev.coco_eval["bbox"]))
            ev.coco_eval["bbox"].eval = {"precision": _precision(1)}
            self.assertIsNotNone(get_precision(ev.coco_eval["bbox"]))
        finally:
            for name, mod in saved.items():
                if mod is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = mod
            sys.modules.pop("engine.data.dataset.hierarchy_eval", None)


if __name__ == "__main__":
    unittest.main()
