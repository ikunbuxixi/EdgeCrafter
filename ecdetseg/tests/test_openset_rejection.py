"""Unit tests for hierarchical open-set rejection (拒识).

Official / non-fallback paths must stay unchanged. Tensor tests require torch.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import importlib.util


def _load_pure(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_hier = _load_pure("hierarchy", "engine/edgecrafter/hierarchy.py")
format_hierarchical_caption = _hier.format_hierarchical_caption

# Import openset by file after registering a tiny package so relative imports work
# if a helper is later expanded. resolve_* does not need torch.
import types

_ec_pkg = types.ModuleType("engine")
_ec_pkg.__path__ = [str(ROOT / "engine")]
sys.modules.setdefault("engine", _ec_pkg)
_edge_pkg = types.ModuleType("engine.edgecrafter")
_edge_pkg.__path__ = [str(ROOT / "engine" / "edgecrafter")]
sys.modules.setdefault("engine.edgecrafter", _edge_pkg)
sys.modules.setdefault("engine.edgecrafter.hierarchy", _hier)

_openset = _load_pure("engine.edgecrafter.openset", "engine/edgecrafter/openset.py")
resolve_fallback_species_ids = _openset.resolve_fallback_species_ids
resolve_openset_state = _openset.resolve_openset_state
known_class_average_precision = _openset.known_class_average_precision


class _FakeHier:
    def __init__(self):
        self.species = ["豹猫", "白鹭", "人", "其他"]
        self.families = ["兽", "鸟", "人"]
        self.species_to_family = [0, 1, 2, 0]
        self.species_name_to_id = {n: i for i, n in enumerate(self.species)}
        self.fallback_species = ["其他"]
        self.leaf_classes = ["人"]


def _require_torch():
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def _install_engine_stubs():
    """Stub heavy engine.core / dist imports so criterion and friends can load."""
    import types

    def _pkg(name, path=None):
        mod = sys.modules.get(name)
        if mod is None:
            mod = types.ModuleType(name)
            sys.modules[name] = mod
        if path is not None:
            mod.__path__ = [str(path)]
        return mod

    engine_dir = ROOT / "engine"
    _pkg("engine", engine_dir)
    _pkg("engine.edgecrafter", engine_dir / "edgecrafter")
    core = _pkg("engine.core", engine_dir / "core")
    core.register = lambda *a, **k: (lambda cls: cls)
    misc = _pkg("engine.misc", engine_dir / "misc")
    dist = types.ModuleType("engine.misc.dist_utils")
    dist.get_world_size = lambda: 1
    dist.is_dist_available_and_initialized = lambda: False
    dist.is_main_process = lambda: True
    sys.modules["engine.misc.dist_utils"] = dist
    # Prefer already-loaded hierarchy / openset modules.
    sys.modules.setdefault("engine.edgecrafter.hierarchy", _hier)
    sys.modules.setdefault("engine.edgecrafter.openset", _openset)
    return True


class ResolveIdsTests(unittest.TestCase):
    def test_names_from_hierarchy(self):
        ids = resolve_fallback_species_ids(hierarchy=_FakeHier())
        self.assertEqual(ids, [3])

    def test_yaml_names_override(self):
        ids = resolve_fallback_species_ids(fallback_species=["其他"], hierarchy=_FakeHier())
        self.assertEqual(ids, [3])

    def test_explicit_ids_win(self):
        ids = resolve_fallback_species_ids(
            fallback_species=["其他"], hierarchy=_FakeHier(), fallback_species_ids=[9]
        )
        self.assertEqual(ids, [9])

    def test_official_empty(self):
        ids = resolve_fallback_species_ids()
        self.assertEqual(ids, [])
        hier, ids, enabled = resolve_openset_state()
        self.assertIsNone(hier)
        self.assertEqual(ids, [])
        self.assertFalse(enabled)

    def test_hierarchy_without_fallback_disabled(self):
        hier = _FakeHier()
        hier.fallback_species = []
        _, ids, enabled = resolve_openset_state(hierarchy=hier, fallback_species=[])
        self.assertEqual(ids, [])
        self.assertFalse(enabled)


class CaptionRejectionTests(unittest.TestCase):
    def test_low_known_score_hides_species(self):
        text = format_hierarchical_caption(
            "兽", 0.93, "豹猫", 0.41,
            leaf_classes=["人"], fallback_species=["其他"],
            known_species_thresh=0.5,
        )
        self.assertEqual(text, "兽 0.93")
        self.assertNotIn("豹猫", text)

    def test_high_known_score_shows_species(self):
        text = format_hierarchical_caption(
            "兽", 0.93, "豹猫", 0.88,
            leaf_classes=["人"], fallback_species=["其他"],
            known_species_thresh=0.5,
        )
        self.assertEqual(text, "兽 0.93 / 豹猫 0.88")

    def test_coarse_disagreement_hides_species(self):
        text = format_hierarchical_caption(
            "兽", 0.93, "白鹭", 0.90,
            leaf_classes=["人"], fallback_species=["其他"],
            known_species_thresh=0.5,
            species_agrees_with_coarse=False,
        )
        self.assertEqual(text, "兽 0.93")
        self.assertNotIn("白鹭", text)

    def test_without_thresh_official_dual_format_unchanged(self):
        text = format_hierarchical_caption("兽", 0.90, "野猪 Sus scrofa", 0.85)
        self.assertEqual(text, "兽 0.90 / 野猪 Sus scrofa 0.85")

    def test_fallback_name_still_safety_net(self):
        text = format_hierarchical_caption(
            "兽", 0.93, "其他", 0.99,
            leaf_classes=["人"], fallback_species=["其他"],
            known_species_thresh=0.5,
        )
        self.assertEqual(text, "兽 0.93")
        self.assertNotIn("其他", text)

    def test_person_leaf_still_only_person(self):
        text = format_hierarchical_caption(
            "人", 0.88, "人", 0.87,
            leaf_classes=["人"], fallback_species=["其他"],
            known_species_thresh=0.5,
        )
        self.assertEqual(text, "人 0.88")


@unittest.skipUnless(_require_torch(), "torch is required")
class TensorOpensetTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        _install_engine_stubs()

    def test_mal_remap_zeroes_species_targets(self):
        from engine.edgecrafter.openset import remap_fallback_species_targets
        import torch.nn.functional as F

        torch = self.torch
        labels = torch.tensor([0, 3, 1])  # 3 is fallback
        remapped = remap_fallback_species_targets(labels, [3], background_index=4)
        self.assertEqual(remapped.tolist(), [0, 4, 1])
        one_hot = F.one_hot(remapped, num_classes=5)[..., :-1]
        # Fallback row is all zeros: every known species is a negative.
        self.assertTrue(torch.equal(one_hot[1], torch.zeros(4)))
        self.assertEqual(int(one_hot[0].argmax()), 0)
        self.assertEqual(int(one_hot[2].argmax()), 1)

    def test_mal_remap_noop_without_fallback(self):
        from engine.edgecrafter.openset import remap_fallback_species_targets

        torch = self.torch
        labels = torch.tensor([0, 3, 1])
        out = remap_fallback_species_targets(labels, [], background_index=4)
        self.assertTrue(torch.equal(out, labels))

    def test_loss_labels_mal_uses_remap(self):
        from engine.edgecrafter.criterion import ECCriterion
        from engine.edgecrafter.matcher import HungarianMatcher

        torch = self.torch
        matcher = HungarianMatcher(
            weight_dict={"cost_class": 2, "cost_bbox": 5, "cost_giou": 2},
            use_focal_loss=True,
        )
        crit = ECCriterion(
            matcher=matcher,
            weight_dict={"loss_mal": 1},
            losses=["mal"],
            num_classes=4,
            fallback_species_ids=[3],
            num_coarse_classes=3,
        )
        self.assertTrue(crit.openset_enabled)
        self.assertEqual(crit.fallback_species_ids, [3])

        # One matched query whose GT is fallback class 3.
        outputs = {
            "pred_logits": torch.zeros(1, 2, 4),
            "pred_boxes": torch.tensor([[[0.5, 0.5, 0.2, 0.2], [0.1, 0.1, 0.1, 0.1]]]),
        }
        targets = [{"labels": torch.tensor([3]), "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]])}]
        indices = [(torch.tensor([0]), torch.tensor([0]))]
        # Build the one-hot the same way loss_labels_mal does after remap.
        from engine.edgecrafter.openset import remap_fallback_species_targets
        import torch.nn.functional as F

        idx = crit._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes_o = remap_fallback_species_targets(target_classes_o, crit.fallback_species_ids, crit.num_classes)
        target_classes = torch.full(outputs["pred_logits"].shape[:2], crit.num_classes, dtype=torch.int64)
        target_classes[idx] = target_classes_o
        target = F.one_hot(target_classes, num_classes=crit.num_classes + 1)[..., :-1]
        self.assertTrue(torch.equal(target[0, 0], torch.zeros(4)))
        # Unmatched query is also all-zero (background).
        self.assertTrue(torch.equal(target[0, 1], torch.zeros(4)))

        losses = crit.loss_labels_mal(outputs, targets, indices, num_boxes=1)
        self.assertIn("loss_mal", losses)
        self.assertTrue(torch.isfinite(losses["loss_mal"]))

    def test_consistency_skips_fallback_matches(self):
        from engine.edgecrafter.criterion import ECCriterion
        from engine.edgecrafter.matcher import HungarianMatcher

        torch = self.torch
        matcher = HungarianMatcher(
            weight_dict={"cost_class": 2, "cost_bbox": 5, "cost_giou": 2},
            use_focal_loss=True,
        )
        crit = ECCriterion(
            matcher=matcher,
            weight_dict={"loss_consistency": 1},
            losses=["consistency"],
            num_classes=4,
            num_coarse_classes=3,
            fallback_species_ids=[3],
        )
        # species 0 -> family 0, fallback 3 -> family 0, but consistency should skip 3
        crit.species_to_family_matrix = torch.tensor([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
        ])
        outputs = {
            "pred_logits": torch.zeros(1, 2, 4),
            "pred_coarse_logits": torch.zeros(1, 2, 3),
            "pred_boxes": torch.tensor([[[0.5, 0.5, 0.2, 0.2], [0.2, 0.2, 0.1, 0.1]]]),
        }
        targets = [{"labels": torch.tensor([3, 0]), "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.2, 0.2, 0.1, 0.1]])}]
        # Only the fallback box is matched first; should return zero consistency.
        indices_only_fb = [(torch.tensor([0]), torch.tensor([0]))]
        loss_fb = crit.loss_consistency(outputs, targets, indices_only_fb, num_boxes=1)
        self.assertEqual(float(loss_fb["loss_consistency"]), 0.0)

        # Matching the known species still computes a loss (may be ~0 with zeros, but tensor has grad path).
        indices_known = [(torch.tensor([1]), torch.tensor([1]))]
        loss_known = crit.loss_consistency(outputs, targets, indices_known, num_boxes=1)
        self.assertIn("loss_consistency", loss_known)

    def test_matcher_zeros_cost_class_for_fallback(self):
        from engine.edgecrafter.openset import zero_species_cost_for_fallback
        from engine.edgecrafter.matcher import HungarianMatcher

        torch = self.torch
        cost = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        tgt_ids = torch.tensor([0, 3, 1])
        out = zero_species_cost_for_fallback(cost, tgt_ids, [3])
        self.assertEqual(out[:, 1].tolist(), [0.0, 0.0])
        self.assertEqual(out[:, 0].tolist(), [1.0, 4.0])
        noop = zero_species_cost_for_fallback(cost, tgt_ids, [])
        self.assertTrue(torch.equal(noop, cost))

        matcher = HungarianMatcher(
            weight_dict={"cost_class": 2, "cost_bbox": 5, "cost_giou": 2, "cost_coarse": 1},
            use_focal_loss=True,
            fallback_species_ids=[3],
            num_coarse_classes=3,
        )
        self.assertTrue(matcher.openset_enabled)
        outputs = {
            "pred_logits": torch.zeros(1, 3, 4),
            "pred_boxes": torch.tensor([[[0.5, 0.5, 0.2, 0.2], [0.1, 0.1, 0.2, 0.2], [0.8, 0.8, 0.2, 0.2]]]),
            "pred_coarse_logits": torch.zeros(1, 3, 3),
        }
        # Two targets: known class 0 and fallback class 3, identical boxes to query 0 and 1
        targets = [{
            "labels": torch.tensor([0, 3]),
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.1, 0.1, 0.2, 0.2]]),
            "family_labels": torch.tensor([0, 0]),
        }]
        result = matcher(outputs, targets)
        self.assertIn("indices", result)
        self.assertEqual(len(result["indices"][0][0]), 2)

    def test_dn_uses_padding_and_skips_noise(self):
        from engine.edgecrafter.openset import remap_dn_query_classes
        from engine.edgecrafter.denoising import get_contrastive_denoising_training_group

        torch = self.torch
        # Helper: fallback -> padding id
        query = torch.tensor([[0, 3, 4]], dtype=torch.int32)  # 4 is already pad slot unused
        pad = torch.tensor([[True, True, False]])
        out, is_fb = remap_dn_query_classes(query, pad, [3], num_classes=4)
        self.assertEqual(out[0, 1].item(), 4)
        self.assertEqual(out[0, 0].item(), 0)
        self.assertEqual(is_fb.tolist(), [[False, True, False]])

        # Full DN: force label_noise_ratio=1 so every eligible pad position would be noised.
        torch.manual_seed(0)
        class_embed = torch.nn.Embedding(5, 8, padding_idx=4)
        targets = [{"labels": torch.tensor([3]), "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]])}]
        logits, bbox, attn, meta = get_contrastive_denoising_training_group(
            targets,
            num_classes=4,
            num_queries=10,
            class_embed=class_embed,
            num_denoising=4,
            label_noise_ratio=1.0,
            box_noise_scale=1.0,
            fallback_species_ids=[3],
        )
        # Reconstruct classes? The function doesn't return class ids. Check embeddings
        # equal the padding embed for every query that came from the single fallback GT.
        pad_embed = class_embed.weight[4].detach()
        # All DN class queries (before regular queries) that correspond to the GT
        # should use the padding embed. With 1 GT, groups = num_denoising // 1 = 4,
        # tiled 2 * 4 = 8 DN slots? num_group = 4, tile 2*4=8, but wait
        # num_denoising arg is 4, max_gt=1, num_group = 4//1=4, total DN = 1*2*4=8.
        self.assertIsNotNone(logits)
        # padding embed is zeros typically for padding_idx, and all fallback slots should match it.
        # Official path without fallback would embed class 3, which was randomly init (not zeros).
        # After remap, fallback slots equal pad embed.
        dn_logits = logits  # [bs, max_gt * 2 * num_group, dim] = [1, 8, 8]
        self.assertTrue(torch.allclose(dn_logits[0], pad_embed.expand_as(dn_logits[0]), atol=1e-6))

        # Official / no fallback: classes may be noised, so not all equal to class-3 embed.
        torch.manual_seed(0)
        logits2, _, _, _ = get_contrastive_denoising_training_group(
            targets,
            num_classes=4,
            num_queries=10,
            class_embed=class_embed,
            num_denoising=4,
            label_noise_ratio=1.0,
            box_noise_scale=1.0,
            fallback_species_ids=None,
        )
        class3 = class_embed.weight[3].detach()
        # With noise ratio 1.0 (mask thresh 0.5), some slots should differ from class 3
        # and none should have been forced to padding.
        equal_pad = torch.allclose(logits2[0], pad_embed.expand_as(logits2[0]), atol=1e-6)
        self.assertFalse(equal_pad)

    def test_query_selection_uses_max_known_and_coarse(self):
        from engine.edgecrafter.openset import encoder_select_rank_scores

        torch = self.torch
        # Shape [1, 3 queries, 4 classes]. Fallback is class 3.
        # Query 0: high fallback logit only
        # Query 1: high known species
        # Query 2: low species, high coarse
        species = torch.tensor([[
            [0.0, 0.0, 0.0, 10.0],
            [8.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ]])
        coarse = torch.tensor([[
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 9.0, 0.0],
        ]])
        rank = encoder_select_rank_scores(species, coarse, fallback_ids=[3])
        # Query 0: known max ~ 0.5 (sigmoid 0), coarse ~0.5 → low
        # Actually sigmoid(0)=0.5, sigmoid(10) masked. species_score=0.5, coarse amax sigmoid(0)=0.5
        # Query 1: sigmoid(8)~1
        # Query 2: species 0.5, coarse sigmoid(9)~1
        self.assertGreater(float(rank[0, 1]), float(rank[0, 0]))
        self.assertGreater(float(rank[0, 2]), float(rank[0, 0]))

        # Official max-logit would have ranked query 0 first (logit 10).
        official = species.max(-1).values
        self.assertGreater(float(official[0, 0]), float(official[0, 1]))

        # _select_topk integration via a thin dummy
        from engine.edgecrafter.decoder import ECTransformer

        class _Dummy:
            query_select_method = "default"
            openset_enabled = True
            fallback_species_ids = [3]
            training = True

        memory = torch.zeros(1, 3, 2)
        anchors = torch.zeros(1, 3, 4)
        topk_memory, topk_logits, topk_anchors, topk_ind = ECTransformer._select_topk(
            _Dummy(), memory, species, anchors, topk=2, return_index=True, outputs_coarse=coarse
        )
        chosen = set(int(x) for x in topk_ind[0].tolist())
        self.assertIn(1, chosen)
        self.assertIn(2, chosen)
        self.assertNotIn(0, chosen)

        # Official path (openset off) keeps default logits.max and would pick query 0
        class _Official:
            query_select_method = "default"
            openset_enabled = False
            fallback_species_ids = []
            training = True

        _, _, _, official_ind = ECTransformer._select_topk(
            _Official(), memory, species, anchors, topk=2, return_index=True, outputs_coarse=coarse
        )
        official_chosen = set(int(x) for x in official_ind[0].tolist())
        self.assertIn(0, official_chosen)

    def test_inference_mask_threshold_and_agreement(self):
        from engine.edgecrafter.openset import apply_known_species_decision
        from engine.edgecrafter.postprocessor import PostProcessor

        torch = self.torch
        # species_to_family: 0 兽, 1 鸟, 2 人, 3 其他->兽
        mapping = [0, 1, 2, 0]
        # Batch of 4 queries:
        # 0: 豹猫 0.88, coarse 兽 -> accept
        # 1: 豹猫 0.20, coarse 兽 -> reject (low score)
        # 2: 白鹭 0.90, coarse 兽 -> reject (disagree)
        # 3: high 其他 only, known ~0, coarse 兽 -> reject
        species_prob = torch.zeros(1, 4, 4)
        species_prob[0, 0, 0] = 0.88
        species_prob[0, 1, 0] = 0.20
        species_prob[0, 2, 1] = 0.90
        species_prob[0, 3, 3] = 0.99
        family_labels = torch.tensor([[0, 0, 0, 0]])  # all 兽
        labels, scores, accepted = apply_known_species_decision(
            species_prob, family_labels, [3], mapping, 0.5
        )
        self.assertEqual(labels[0].tolist(), [0, 3, 3, 3])
        self.assertEqual(accepted[0].tolist(), [True, False, False, False])
        self.assertAlmostEqual(float(scores[0, 0]), 0.88, places=5)

        # PostProcessor end-to-end with logits (inverse sigmoid of the probs above is unnecessary;
        # feed large logits so sigmoid is close).
        def _logit(p):
            p = min(max(p, 1e-6), 1 - 1e-6)
            return float(torch.tensor(p).logit())

        pp = PostProcessor(
            num_classes=4,
            use_focal_loss=True,
            num_top_queries=4,
            fallback_species_ids=[3],
            num_coarse_classes=3,
            species_to_family=mapping,
            known_species_thresh=0.5,
        )
        self.assertTrue(pp.openset_enabled)
        logits = torch.full((1, 4, 4), -10.0)
        logits[0, 0, 0] = _logit(0.88)
        logits[0, 1, 0] = _logit(0.20)
        logits[0, 2, 1] = _logit(0.90)
        logits[0, 3, 3] = _logit(0.99)
        coarse = torch.full((1, 4, 3), -10.0)
        coarse[0, :, 0] = _logit(0.93)
        boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.2]] * 4])
        outputs = {"pred_logits": logits, "pred_boxes": boxes, "pred_coarse_logits": coarse}
        orig = torch.tensor([[100.0, 100.0]])
        results = pp(outputs, orig)
        labs = results[0]["labels"].tolist()
        self.assertEqual(labs.count(0), 1)
        self.assertEqual(labs.count(3), 3)
        acc_idx = labs.index(0)
        self.assertAlmostEqual(float(results[0]["scores"][acc_idx]), 0.88, places=2)
        self.assertEqual(results[0]["family_labels"].tolist(), [0, 0, 0, 0])

        # Deploy still returns 5 tensors for hierarchical detection.
        pp.deploy()
        deployed = pp(outputs, orig)
        self.assertEqual(len(deployed), 5)

        # Official / no-fallback postprocessor still argmaxes including class 3.
        official = PostProcessor(num_classes=4, use_focal_loss=True, num_top_queries=4)
        self.assertFalse(official.openset_enabled)
        official_out = official(outputs, orig)
        self.assertIn("family_labels", official_out[0])
        official_labs = official_out[0]["labels"].tolist()
        # Official argmax keeps low-score 豹猫 (class 0) and high-score 其他 (class 3)
        # and 白鹭 (class 1). Open-set remapping is off, so class 0 appears twice.
        self.assertEqual(sorted(official_labs), [0, 0, 1, 3])

    def test_official_postprocessor_without_coarse_unchanged(self):
        from engine.edgecrafter.postprocessor import PostProcessor

        torch = self.torch
        pp = PostProcessor(num_classes=80, use_focal_loss=True, num_top_queries=3)
        self.assertFalse(pp.openset_enabled)
        logits = torch.zeros(1, 2, 80)
        logits[0, 0, 5] = 8.0
        logits[0, 1, 7] = 7.0
        boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.2], [0.3, 0.3, 0.1, 0.1]]])
        orig = torch.tensor([[100.0, 80.0]])
        out = pp({"pred_logits": logits, "pred_boxes": boxes}, orig)
        self.assertNotIn("family_labels", out[0])
        self.assertEqual(int(out[0]["labels"][0].item()), 5)

        pp.deploy()
        deployed = pp({"pred_logits": logits, "pred_boxes": boxes}, orig)
        self.assertEqual(len(deployed), 3)

    def test_known_species_ap_excludes_fallback(self):
        import numpy as np

        # precision [T, R, K, A, M] with 3 classes, class 2 is fallback
        prec = np.zeros((2, 4, 3, 4, 3), dtype=np.float64)
        prec[:, :, 0, 0, -1] = 0.8
        prec[:, :, 1, 0, -1] = 0.4
        prec[:, :, 2, 0, -1] = 0.1
        ap, ap50, n = known_class_average_precision(prec, fallback_ids=[2])
        self.assertEqual(n, 2)
        self.assertAlmostEqual(ap, 60.0, places=5)  # mean of 80 and 40
        self.assertAlmostEqual(ap50, 60.0, places=5)


if __name__ == "__main__":
    unittest.main()
