"""Helpers for class-wise COCO AP tables used after official or hierarchical eval."""

from __future__ import annotations

from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple


def iter_classwise_sources(evaluator: Any) -> Iterator[Tuple[Optional[str], Optional[Sequence[str]], Dict[str, Any]]]:
    """Yield ``(title, labels, coco_eval_dict)`` for each class-wise AP table.

    Hierarchical evaluators expose separate species and family COCOeval maps.
    Official ``CocoEvaluator`` yields a single untitled source.
    """
    species = getattr(evaluator, "species_evaluator", None)
    family = getattr(evaluator, "family_evaluator", None)
    if species is not None and family is not None:
        yield (
            "Species-level",
            getattr(species, "labels", None),
            getattr(species, "coco_eval", {}) or {},
        )
        yield (
            "Family-level",
            getattr(family, "labels", None),
            getattr(family, "coco_eval", {}) or {},
        )
        return
    yield None, getattr(evaluator, "labels", None), getattr(evaluator, "coco_eval", {}) or {}


def get_precision(coco_eval_obj: Any):
    """Return ``eval['precision']`` or ``None`` when accumulate() did not populate it."""
    ev = getattr(coco_eval_obj, "eval", None)
    if not isinstance(ev, dict) or "precision" not in ev:
        return None
    return ev["precision"]


def format_classwise_table(
    labels: Sequence[str],
    coco_eval: Dict[str, Any],
    iou_types: Iterable[str],
) -> Optional[Tuple[List[str], List[List[str]]]]:
    """Build class-wise AP / AP50 rows, or ``None`` if no precision array is available."""
    import numpy as np

    res_per_type = {}
    headers = ["class"]
    iou_types = list(iou_types)
    for iou_type in iou_types:
        if iou_type not in coco_eval:
            continue
        precisions = get_precision(coco_eval[iou_type])
        if precisions is None:
            continue
        ap = np.mean(precisions[..., 0, -1], axis=(0, 1)) * 100
        ap_50 = np.mean(precisions[0, :, :, 0, -1], axis=0) * 100
        prefix = "bbox" if iou_type == "bbox" else "segm"
        headers.extend([f"{prefix}-AP", f"{prefix}-AP50"])
        res_per_type[iou_type] = (ap, ap_50)

    if not res_per_type:
        return None

    table_data: List[List[str]] = []
    for k, name in enumerate(labels):
        row = [name]
        for iou_type in iou_types:
            if iou_type not in res_per_type:
                continue
            ap, ap_50 = res_per_type[iou_type]
            if k >= len(ap) or k >= len(ap_50):
                row.extend(["n/a", "n/a"])
            else:
                row.extend([f"{ap[k]:.2f}", f"{ap_50[k]:.2f}"])
        table_data.append(row)
    return headers, table_data


def classwise_heading(title: Optional[str]) -> str:
    if title:
        return f"Class-wise Evaluation Metrics ({title})"
    return "Class-wise Evaluation Metrics"
