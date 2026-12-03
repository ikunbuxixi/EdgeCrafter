"""COCO-style evaluation for species and family heads."""

from __future__ import annotations

import copy
from typing import List, Optional, Sequence

from ...core import register
from .coco_eval import CocoEvaluator
from ...edgecrafter.hierarchy import Hierarchy


def _remap_coco_gt(coco_gt, id_map, categories):
    """Return a coco-like object whose category ids follow *id_map* (old_id -> new_id)."""
    coco = copy.deepcopy(coco_gt)
    dataset = copy.deepcopy(coco.dataset)
    anns = []
    for ann in dataset["annotations"]:
        old = int(ann["category_id"])
        if old not in id_map:
            continue
        ann = dict(ann)
        ann["category_id"] = int(id_map[old])
        anns.append(ann)
    dataset["annotations"] = anns
    dataset["categories"] = categories
    coco.dataset = dataset
    coco.anns = {a["id"]: a for a in anns}
    coco.cats = {c["id"]: c for c in categories}
    img_to_anns = {}
    for ann in anns:
        img_to_anns.setdefault(ann["image_id"], []).append(ann)
    coco.imgToAnns = img_to_anns
    return coco


@register()
class HierarchicalCocoEvaluator:
    """Runs bbox mAP once for species labels and once for family labels."""

    def __init__(
        self,
        coco_gt,
        hierarchy: Hierarchy,
        iou_types=("bbox",),
        verbose=False,
        labels=None,
        fallback_species: Optional[Sequence[str]] = None,
        fallback_species_ids: Optional[Sequence[int]] = None,
        openset_match_iou: float = 0.5,
    ):
        self.hierarchy = hierarchy
        self.iou_types = iou_types
        self.verbose = verbose
        from ...edgecrafter.openset import resolve_fallback_species_ids

        self.fallback_species_ids: List[int] = resolve_fallback_species_ids(
            fallback_species=fallback_species,
            hierarchy=hierarchy,
            fallback_species_ids=fallback_species_ids,
        )
        self.openset_match_iou = float(openset_match_iou)
        self._open_set_counts = {
            "fallback_gt": 0,
            "fallback_reject_ok": 0,  # omitted species name and predicted correct coarse
            "known_gt": 0,
            "known_matched": 0,
            "known_false_reject": 0,  # matched known GT whose pred omitted the species name
        }

        # Map original COCO category ids onto contiguous species / family ids.
        species_id_map = dict(hierarchy.category_id_to_species)
        if not species_id_map and coco_gt is not None:
            name_to_sid = hierarchy.species_name_to_id
            for cat in coco_gt.dataset.get("categories", []):
                if cat["name"] in name_to_sid:
                    species_id_map[int(cat["id"])] = name_to_sid[cat["name"]]
        if not species_id_map:
            # Last resort: assume the GT already uses contiguous species ids.
            species_id_map = {i: i for i in range(hierarchy.num_species)}
            species_id_map.update({i + 1: i for i in range(hierarchy.num_species)})

        family_id_map = {}
        for old, sid in species_id_map.items():
            family_id_map[old] = hierarchy.species_to_family[sid]

        species_cats = [{"id": i, "name": name} for i, name in enumerate(hierarchy.species)]
        family_cats = [{"id": i, "name": name} for i, name in enumerate(hierarchy.families)]

        species_gt = _remap_coco_gt(coco_gt, species_id_map, species_cats)
        family_gt = _remap_coco_gt(coco_gt, family_id_map, family_cats)

        self.species_evaluator = CocoEvaluator(species_gt, list(iou_types), verbose=verbose)
        self.family_evaluator = CocoEvaluator(family_gt, list(iou_types), verbose=verbose)
        self.species_evaluator.labels = hierarchy.species
        self.family_evaluator.labels = hierarchy.families
        self.labels = labels if labels is not None else hierarchy.species

    @property
    def coco_eval(self):
        # Always follow the live species map. A one-time alias set in __init__
        # went stale after cleanup() and later access to eval['precision'] KeyError'd.
        return self.species_evaluator.coco_eval

    def cleanup(self):
        self.species_evaluator.cleanup()
        self.family_evaluator.cleanup()
        if getattr(self, "_open_set_counts", None) is not None:
            self._open_set_counts = {k: 0 for k in self._open_set_counts}

    def update(self, predictions):
        species_preds = {}
        family_preds = {}
        for image_id, pred in predictions.items():
            if pred is None or len(pred) == 0:
                species_preds[image_id] = pred
                family_preds[image_id] = pred
                continue
            species_preds[image_id] = {
                "boxes": pred["boxes"],
                "scores": pred["scores"],
                "labels": pred["labels"],
            }
            if "family_labels" in pred:
                family_preds[image_id] = {
                    "boxes": pred["boxes"],
                    "scores": pred.get("family_scores", pred["scores"]),
                    "labels": pred["family_labels"],
                }
            else:
                family_preds[image_id] = species_preds[image_id]
        self.species_evaluator.update(species_preds)
        self.family_evaluator.update(family_preds)

    def synchronize_between_processes(self):
        self.species_evaluator.synchronize_between_processes()
        self.family_evaluator.synchronize_between_processes()

    def accumulate(self):
        self.species_evaluator.accumulate()
        self.family_evaluator.accumulate()

    def update_open_set(self, predictions, targets):
        """Accumulate reject / false-reject counts from postprocessed preds vs GT.

        Among fallback-GT boxes: a success omits a known species name (predicted
        label is a fallback id) and still predicts the correct coarse class.
        Among known-species GT boxes that match a detection: a false reject is a
        prediction that omitted the species name. Official evaluators have no
        such method, so this is only called when the attribute exists.
        """
        if not self.fallback_species_ids:
            return
        from ...edgecrafter.openset import greedy_iou_match, target_boxes_to_xyxy

        fallback_set = set(self.fallback_species_ids)
        for target in targets:
            image_id = target["image_id"]
            if hasattr(image_id, "item"):
                image_id = image_id.item()
            pred = predictions.get(image_id)
            gt_labels = target["labels"]
            if hasattr(gt_labels, "tolist"):
                gt_lab = [int(x) for x in gt_labels.tolist()]
            else:
                gt_lab = [int(x) for x in gt_labels]
            n_gt = len(gt_lab)
            if n_gt == 0:
                continue
            gt_xyxy = target_boxes_to_xyxy(target)
            if pred is None or len(pred) == 0:
                pred_boxes = gt_xyxy.new_zeros((0, 4))
                pred_labels = []
                pred_family = []
            else:
                pred_boxes = pred["boxes"]
                pred_labels = [int(x) for x in pred["labels"].tolist()]
                if "family_labels" in pred:
                    pred_family = [int(x) for x in pred["family_labels"].tolist()]
                else:
                    pred_family = [int(self.hierarchy.species_to_family[l]) if 0 <= l < len(self.hierarchy.species_to_family) else -1 for l in pred_labels]
            matched = greedy_iou_match(pred_boxes, gt_xyxy, self.openset_match_iou)
            for g, sid in enumerate(gt_lab):
                is_fallback = sid in fallback_set
                if is_fallback:
                    self._open_set_counts["fallback_gt"] += 1
                else:
                    self._open_set_counts["known_gt"] += 1
                p = int(matched[g].item()) if hasattr(matched[g], "item") else int(matched[g])
                if p < 0:
                    continue
                pred_is_fallback = pred_labels[p] in fallback_set
                gt_family = int(self.hierarchy.species_to_family[sid]) if 0 <= sid < len(self.hierarchy.species_to_family) else -1
                pred_fam = pred_family[p] if p < len(pred_family) else -1
                if is_fallback:
                    if pred_is_fallback and pred_fam == gt_family:
                        self._open_set_counts["fallback_reject_ok"] += 1
                else:
                    self._open_set_counts["known_matched"] += 1
                    if pred_is_fallback:
                        self._open_set_counts["known_false_reject"] += 1

    def _known_species_ap(self):
        coco_eval = self.species_evaluator.coco_eval
        if "bbox" not in coco_eval:
            return None, None, 0
        ev = getattr(coco_eval["bbox"], "eval", None)
        if not isinstance(ev, dict) or "precision" not in ev:
            return None, None, 0
        from ...edgecrafter.openset import known_class_average_precision

        return known_class_average_precision(ev["precision"], self.fallback_species_ids)

    def summarize(self):
        print("\n### Species-level detection ###")
        self.species_evaluator.summarize()
        if self.fallback_species_ids:
            ap, ap50, n_cls = self._known_species_ap()
            print("\n### Known-species detection (excluding fallback / 其他) ###")
            if ap is None:
                print("Skipping known-species AP because eval['precision'] is unavailable.")
            else:
                ap50_txt = f"{ap50:.3f}" if ap50 is not None else "n/a"
                print(f"Known-species bbox AP: {ap:.3f}   AP50: {ap50_txt}   ({n_cls} classes)")
                print("Species AP for fallback classes (e.g. 其他) is not a success metric and is expected to drop.")
        print("\n### Family-level detection ###")
        self.family_evaluator.summarize()
        if self.fallback_species_ids:
            print("Fallback species GT (e.g. 其他) still count as their coarse class (兽) in family AP.")
            counts = self._open_set_counts
            fb = counts["fallback_gt"]
            kn = counts["known_matched"]
            reject_rate = (counts["fallback_reject_ok"] / fb) if fb else None
            false_reject = (counts["known_false_reject"] / kn) if kn else None
            print("\n### Open-set rejection (IoU >= {:.2f}) ###".format(self.openset_match_iou))
            if fb:
                print(
                    f"Fallback-GT reject recall: {reject_rate:.4f}  "
                    f"({counts['fallback_reject_ok']}/{fb} omitted a species name and kept coarse 兽/correct family)"
                )
            else:
                print("Fallback-GT reject recall: n/a (no fallback GT boxes)")
            if kn:
                print(
                    f"Known-GT false-reject rate: {false_reject:.4f}  "
                    f"({counts['known_false_reject']}/{kn} matched known-species GT boxes omitted the species name)"
                )
            else:
                print("Known-GT false-reject rate: n/a (no matched known-species GT boxes)")
            print(f"Known-species GT boxes (including unmatched): {counts['known_gt']}")

    def stats(self):
        out = {}
        if "bbox" in self.species_evaluator.coco_eval:
            out["coco_eval_bbox"] = self.species_evaluator.coco_eval["bbox"].stats.tolist()
            out["coco_eval_bbox_family"] = self.family_evaluator.coco_eval["bbox"].stats.tolist()
            if self.fallback_species_ids:
                ap, ap50, n_cls = self._known_species_ap()
                if ap is not None:
                    out["coco_eval_bbox_known"] = [ap, ap50 if ap50 is not None else -1.0, n_cls]
                counts = self._open_set_counts
                fb = counts["fallback_gt"]
                kn = counts["known_matched"]
                out["openset_fallback_reject_recall"] = (counts["fallback_reject_ok"] / fb) if fb else -1.0
                out["openset_known_false_reject"] = (counts["known_false_reject"] / kn) if kn else -1.0
                out["openset_fallback_gt"] = fb
                out["openset_known_matched"] = kn
        return out
