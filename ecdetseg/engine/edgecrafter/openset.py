"""Open-set (拒识) helpers for hierarchical ECDet with fallback species.

All new training and inference behavior is gated on resolved fallback species
ids plus a hierarchical setup (hierarchy file and/or a coarse head). Official
single-label ECDet never configures ``fallback_species`` and must stay unchanged.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Union

# Display / acceptance threshold for a known species name. Tune on val.
# Independent of the box-keeping display threshold (``thresh``).
DEFAULT_KNOWN_SPECIES_THRESH = 0.5
# IoU used when logging reject / false-reject rates against GT boxes.
DEFAULT_OPENSET_MATCH_IOU = 0.5


def resolve_fallback_species_ids(
    fallback_species: Optional[Sequence[str]] = None,
    hierarchy=None,
    fallback_species_ids: Optional[Sequence[int]] = None,
) -> List[int]:
    """Resolve fallback / unknown species to contiguous species-head indices.

    Explicit ``fallback_species_ids`` win. Otherwise names come from the yaml
    list (``fallback_species`` / ``unknown_species``) or, if that is omitted,
    from ``hierarchy.fallback_species``. Names are looked up on the hierarchy;
    unresolved names are skipped. An empty result disables every open-set path.
    """
    if fallback_species_ids:
        seen = set()
        out: List[int] = []
        for i in fallback_species_ids:
            idx = int(i)
            if idx < 0 or idx in seen:
                continue
            seen.add(idx)
            out.append(idx)
        return out
    names: Sequence[str]
    if fallback_species is not None:
        names = fallback_species
    elif hierarchy is not None:
        names = getattr(hierarchy, "fallback_species", ()) or ()
    else:
        return []
    if not names or hierarchy is None:
        return []
    name_to_id = dict(getattr(hierarchy, "species_name_to_id", {}) or {})
    species = list(getattr(hierarchy, "species", []) or [])
    seen = set()
    out = []
    for name in names:
        name = str(name)
        if name in name_to_id:
            idx = int(name_to_id[name])
        elif name in species:
            idx = int(species.index(name))
        else:
            continue
        if idx < 0 or idx in seen:
            continue
        seen.add(idx)
        out.append(idx)
    return out


def load_hierarchy(hierarchy_file: Optional[Union[str, object]] = None):
    """Load a Hierarchy from a path, or return *hierarchy_file* if it already is one."""
    if hierarchy_file is None or hierarchy_file == "":
        return None
    if hasattr(hierarchy_file, "species") and hasattr(hierarchy_file, "species_to_family"):
        return hierarchy_file
    from .hierarchy import Hierarchy

    return Hierarchy.from_file(hierarchy_file)


def resolve_openset_state(
    *,
    hierarchy_file: Optional[Union[str, object]] = None,
    hierarchy=None,
    fallback_species: Optional[Sequence[str]] = None,
    fallback_species_ids: Optional[Sequence[int]] = None,
    num_coarse_classes: int = 0,
):
    """Return ``(hierarchy, fallback_ids, enabled)``.

    Enabled only when at least one fallback id resolves and hierarchical
    detection is on (a hierarchy object/file or a coarse head).
    """
    hier = hierarchy if hierarchy is not None else load_hierarchy(hierarchy_file)
    ids = resolve_fallback_species_ids(
        fallback_species=fallback_species,
        hierarchy=hier,
        fallback_species_ids=fallback_species_ids,
    )
    # Names only resolve when a hierarchy is present, so official single-label
    # configs (no fallback_species / hierarchy_file) stay disabled.
    hierarchical = hier is not None or int(num_coarse_classes or 0) > 0
    enabled = bool(ids) and (hierarchical or bool(fallback_species_ids))
    return hier, ids, enabled


def species_to_family_index(hierarchy, num_classes: int) -> List[int]:
    """Map species id -> family id, or -1 when the species is unknown."""
    mapping = [-1] * int(num_classes)
    if hierarchy is None:
        return mapping
    for sid, fid in enumerate(getattr(hierarchy, "species_to_family", []) or []):
        if 0 <= sid < len(mapping):
            mapping[sid] = int(fid)
    return mapping


def remap_fallback_species_targets(target_classes, fallback_ids: Sequence[int], background_index: int):
    """Send fallback GT class ids to the background index used by unmatched queries.

    ``one_hot(..., background_index + 1)[..., :-1]`` is then all zeros, so species
    MAL / BCE treats every known species as a negative.
    """
    import torch

    if not fallback_ids or target_classes is None or target_classes.numel() == 0:
        return target_classes
    out = target_classes.clone()
    fb = torch.as_tensor(list(fallback_ids), device=out.device, dtype=out.dtype)
    out[torch.isin(out, fb)] = int(background_index)
    return out


def fallback_label_mask(labels, fallback_ids: Sequence[int]):
    """Boolean mask that is True where *labels* is a fallback species id."""
    import torch

    if labels is None:
        raise ValueError("labels is required")
    if not fallback_ids or labels.numel() == 0:
        return torch.zeros_like(labels, dtype=torch.bool)
    fb = torch.as_tensor(list(fallback_ids), device=labels.device, dtype=labels.dtype)
    return torch.isin(labels, fb)


def zero_species_cost_for_fallback(cost_class, tgt_ids, fallback_ids: Sequence[int]):
    """Zero the species classification cost for fallback / open-set targets."""
    if not fallback_ids or cost_class is None or tgt_ids is None or tgt_ids.numel() == 0:
        return cost_class
    import torch

    fb = torch.as_tensor(list(fallback_ids), device=tgt_ids.device, dtype=tgt_ids.dtype)
    col_mask = torch.isin(tgt_ids, fb)
    if not bool(col_mask.any()):
        return cost_class
    out = cost_class.clone()
    out[:, col_mask] = 0
    return out


def remap_dn_query_classes(input_query_class, pad_gt_mask, fallback_ids: Sequence[int], num_classes: int):
    """Replace fallback DN labels with the padding class id ``num_classes``.

    Returns ``(query_class, is_fallback)``. ``is_fallback`` is aligned with
    *input_query_class* and should be used to skip label noise into a known species.
    """
    import torch

    if not fallback_ids:
        is_fallback = torch.zeros_like(input_query_class, dtype=torch.bool)
        return input_query_class, is_fallback
    fb = torch.as_tensor(list(fallback_ids), device=input_query_class.device, dtype=input_query_class.dtype)
    is_fallback = torch.isin(input_query_class, fb) & pad_gt_mask.bool()
    out = input_query_class.clone()
    out = torch.where(is_fallback, torch.full_like(out, int(num_classes)), out)
    return out, is_fallback


def encoder_select_rank_scores(species_logits, coarse_logits=None, fallback_ids: Optional[Sequence[int]] = None):
    """Rank encoder queries by ``max(known-species score, coarse score)``.

    Fallback species logits are masked so a suppressed unknown box can still
    enter the decoder through the coarse head. Scores are sigmoid probabilities,
    matching hierarchical inference ranking.
    """
    import torch

    known = species_logits
    if fallback_ids:
        known = species_logits.clone()
        idx = torch.as_tensor(list(fallback_ids), device=species_logits.device, dtype=torch.long)
        known[..., idx] = float("-inf")
    species_score = known.sigmoid().amax(dim=-1)
    if coarse_logits is None:
        return species_score
    coarse_score = coarse_logits.sigmoid().amax(dim=-1)
    return torch.maximum(species_score, coarse_score)


def apply_known_species_decision(
    species_prob,
    family_labels,
    fallback_ids: Sequence[int],
    species_to_family: Sequence[int],
    known_species_thresh: float,
):
    """Mask fallback logits and accept a known species only if it clears the threshold and agrees with the coarse class.

    Returns ``(labels, known_scores, accepted)``. Rejected queries are labeled with
    the first fallback id so existing caption logic (show only the coarse class)
    remains a safety net, and known-species AP is not polluted.
    """
    import torch

    if not fallback_ids:
        scores, labels = species_prob.max(dim=-1)
        accepted = torch.ones_like(labels, dtype=torch.bool)
        return labels, scores, accepted

    known_prob = species_prob.clone()
    idx = torch.as_tensor(list(fallback_ids), device=species_prob.device, dtype=torch.long)
    known_prob[..., idx] = 0
    known_scores, known_labels = known_prob.max(dim=-1)

    if not torch.is_tensor(species_to_family):
        mapping = torch.as_tensor(list(species_to_family), device=species_prob.device, dtype=torch.long)
    else:
        mapping = species_to_family.to(device=species_prob.device, dtype=torch.long)
    if mapping.numel() == 0:
        agree = torch.zeros_like(known_labels, dtype=torch.bool)
    else:
        in_range = (known_labels >= 0) & (known_labels < mapping.numel())
        safe = known_labels.clamp(min=0, max=max(int(mapping.numel()) - 1, 0))
        mapped = mapping[safe]
        agree = in_range & (mapped == family_labels) & (mapped >= 0)

    accepted = (known_scores >= float(known_species_thresh)) & agree
    fallback_id = int(fallback_ids[0])
    labels = torch.where(accepted, known_labels, torch.full_like(known_labels, fallback_id))
    return labels, known_scores, accepted


def target_boxes_to_xyxy(target, pred_boxes=None):
    """Convert a dataset target's boxes to absolute xyxy in original-image pixels."""
    import torch

    from .box_ops import box_cxcywh_to_xyxy

    boxes = target["boxes"]
    if hasattr(boxes, "as_subclass"):
        try:
            boxes = boxes.as_subclass(torch.Tensor)
        except Exception:
            boxes = torch.as_tensor(boxes)
    else:
        boxes = torch.as_tensor(boxes)
    if boxes.numel() == 0:
        return boxes.new_zeros((0, 4))

    orig = target.get("orig_size")
    if orig is None and pred_boxes is not None and pred_boxes.numel():
        # Fall back to the prediction coordinate frame when orig_size is missing.
        return boxes
    if orig is not None:
        orig = torch.as_tensor(orig, device=boxes.device, dtype=torch.float32).reshape(-1)
        ow, oh = float(orig[0]), float(orig[1])
    else:
        ow = oh = None

    cur = target.get("size")
    if cur is not None:
        cur = torch.as_tensor(cur, device=boxes.device, dtype=torch.float32).reshape(-1)
        cw, ch = float(cur[0]), float(cur[1])
    else:
        cw, ch = ow, oh

    max_val = float(boxes.max().item())
    # Normalized cxcywh (training / some val pipelines).
    if max_val <= 1.5 and ow is not None:
        xyxy = box_cxcywh_to_xyxy(boxes.float())
        scale = torch.tensor([ow, oh, ow, oh], device=boxes.device, dtype=xyxy.dtype)
        return xyxy * scale

    xyxy = boxes.float()
    if ow is not None and cw and ch and (abs(cw - ow) > 0.5 or abs(ch - oh) > 0.5):
        xyxy = xyxy.clone()
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]] * (ow / cw)
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]] * (oh / ch)
    return xyxy


def greedy_iou_match(pred_xyxy, gt_xyxy, iou_thresh: float = DEFAULT_OPENSET_MATCH_IOU):
    """Greedy one-to-one match of predictions to GT by IoU. Returns pred_idx per GT or -1."""
    import torch

    from .box_ops import box_iou

    n_gt = gt_xyxy.shape[0]
    matched = torch.full((n_gt,), -1, dtype=torch.long, device=gt_xyxy.device)
    if n_gt == 0 or pred_xyxy is None or pred_xyxy.numel() == 0:
        return matched
    ious, _ = box_iou(pred_xyxy, gt_xyxy)
    # Greedy: repeatedly take the global max remaining IoU.
    iou = ious.clone()
    pred_used = torch.zeros(iou.shape[0], dtype=torch.bool, device=iou.device)
    gt_used = torch.zeros(n_gt, dtype=torch.bool, device=iou.device)
    for _ in range(min(iou.shape[0], n_gt)):
        if not bool((~pred_used).any()) or not bool((~gt_used).any()):
            break
        tmp = iou.clone()
        tmp[pred_used] = -1
        tmp[:, gt_used] = -1
        flat = int(tmp.argmax().item())
        p = flat // n_gt
        g = flat % n_gt
        if float(tmp[p, g]) < float(iou_thresh):
            break
        matched[g] = p
        pred_used[p] = True
        gt_used[g] = True
    return matched


def known_class_average_precision(precision, fallback_ids: Sequence[int]):
    """Mean COCO-style AP / AP50 over non-fallback classes with valid precision.

    *precision* has pycocotools shape ``[T, R, K, A, M]``. Entries of ``-1``
    (class has no GT) are ignored. Returns ``(ap, ap50, n_classes)`` or
    ``(None, None, 0)`` when nothing is valid.
    """
    import numpy as np

    if precision is None:
        return None, None, 0
    prec = np.asarray(precision)
    if prec.ndim != 5:
        return None, None, 0
    num_classes = prec.shape[2]
    skip = set(int(i) for i in (fallback_ids or []) if 0 <= int(i) < num_classes)
    aps = []
    ap50s = []
    for k in range(num_classes):
        if k in skip:
            continue
        # area=all (0), maxdets=last (usually 100)
        cls = prec[:, :, k, 0, -1]
        valid = cls[cls > -1]
        if valid.size == 0:
            continue
        aps.append(float(valid.mean()) * 100.0)
        iou50 = prec[0, :, k, 0, -1]
        valid50 = iou50[iou50 > -1]
        if valid50.size:
            ap50s.append(float(valid50.mean()) * 100.0)
    if not aps:
        return None, None, 0
    ap50 = float(sum(ap50s) / len(ap50s)) if ap50s else None
    return float(sum(aps) / len(aps)), ap50, len(aps)
