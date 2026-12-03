"""COCO-style evaluation for species and family heads."""

from __future__ import annotations

import copy
from typing import Optional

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

    def __init__(self, coco_gt, hierarchy: Hierarchy, iou_types=("bbox",), verbose=False, labels=None):
        self.hierarchy = hierarchy
        self.iou_types = iou_types
        self.verbose = verbose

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

    def summarize(self):
        print("\n### Species-level detection ###")
        self.species_evaluator.summarize()
        print("\n### Family-level detection ###")
        self.family_evaluator.summarize()

    def stats(self):
        out = {}
        if "bbox" in self.species_evaluator.coco_eval:
            out["coco_eval_bbox"] = self.species_evaluator.coco_eval["bbox"].stats.tolist()
            out["coco_eval_bbox_family"] = self.family_evaluator.coco_eval["bbox"].stats.tolist()
        return out
