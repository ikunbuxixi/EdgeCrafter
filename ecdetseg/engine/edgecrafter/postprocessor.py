"""
Copied from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from ..core import register

__all__ = ['PostProcessor']


def mod(a, b):
    out = a - a // b * b
    return out

# Deploy-mode output order. Keep in sync with PostProcessor.forward when deploy_mode is True.
# Official detection:        labels, boxes, scores
# Official segmentation:     labels, boxes, scores, masks
# Hierarchical detection:    labels, boxes, scores, family_labels, family_scores
# Hierarchical segmentation: labels, boxes, scores, family_labels, family_scores, masks


def deploy_output_names(has_family: bool, has_masks: bool):
    """Return ONNX / TensorRT output names for a deploy-mode model."""
    names = ['labels', 'boxes', 'scores']
    if has_family:
        names.extend(['family_labels', 'family_scores'])
    if has_masks:
        names.append('masks')
    return names


def infer_deploy_layout(num_outputs: int):
    """Return (output_names, has_family, has_masks) from a deploy-mode tuple length."""
    mapping = {
        3: (False, False),
        4: (False, True),
        5: (True, False),
        6: (True, True),
    }
    if num_outputs not in mapping:
        raise ValueError(
            f'Unexpected deploy output count {num_outputs}; expected 3 or 4 '
            f'(official detection/segmentation) or 5 or 6 (hierarchical).'
        )
    has_family, has_masks = mapping[num_outputs]
    return deploy_output_names(has_family, has_masks), has_family, has_masks


def unpack_deploy_outputs(outputs):
    """Unpack a deploy-mode tuple or name->tensor mapping into a standard dict."""
    if isinstance(outputs, dict):
        has_family = 'family_labels' in outputs
        has_masks = 'masks' in outputs
        return outputs, has_family, has_masks
    if not isinstance(outputs, (tuple, list)):
        raise TypeError(f'Expected a deploy output tuple or dict, got {type(outputs)!r}')
    names, has_family, has_masks = infer_deploy_layout(len(outputs))
    return {name: value for name, value in zip(names, outputs)}, has_family, has_masks


def deploy_layout_from_names(names):
    """Return (output_names, has_family, has_masks) from exported tensor names."""
    names = list(names or [])
    if names and 'labels' in names and 'boxes' in names and 'scores' in names:
        return names, 'family_labels' in names, 'masks' in names
    return infer_deploy_layout(len(names))


def unpack_named_deploy_outputs(values, names=None):
    """Unpack session outputs, preferring exported tensor names when present."""
    if names and 'labels' in names and 'boxes' in names and 'scores' in names:
        outputs = {name: value for name, value in zip(names, values)}
        return outputs, 'family_labels' in outputs, 'masks' in outputs
    return unpack_deploy_outputs(values)


@register()
class PostProcessor(nn.Module):
    __share__ = [
        'num_classes',
        'use_focal_loss',
        'num_top_queries',
        'remap_mscoco_category',
        'hierarchy_file',
        'fallback_species',
        'known_species_thresh',
        'num_coarse_classes',
    ]

    def __init__(
        self,
        num_classes=80,
        use_focal_loss=True,
        num_top_queries=300,
        remap_mscoco_category=False,
        hierarchy_file=None,
        fallback_species=None,
        fallback_species_ids=None,
        known_species_thresh=0.5,
        num_coarse_classes=0,
        species_to_family=None,
    ) -> None:
        super().__init__()
        self.use_focal_loss = use_focal_loss
        self.num_top_queries = num_top_queries
        self.num_classes = int(num_classes)
        self.remap_mscoco_category = remap_mscoco_category
        self.deploy_mode = False
        self.known_species_thresh = float(known_species_thresh) if known_species_thresh is not None else 0.5
        from .openset import resolve_openset_state, species_to_family_index
        hier, self.fallback_species_ids, self.openset_enabled = resolve_openset_state(
            hierarchy_file=hierarchy_file,
            fallback_species=fallback_species,
            fallback_species_ids=fallback_species_ids,
            num_coarse_classes=num_coarse_classes,
        )
        if species_to_family is not None:
            self.species_to_family = [int(x) for x in species_to_family]
        else:
            self.species_to_family = species_to_family_index(hier, self.num_classes)

    def extra_repr(self) -> str:
        return f'use_focal_loss={self.use_focal_loss}, num_classes={self.num_classes}, num_top_queries={self.num_top_queries}'

    # def forward(self, outputs, orig_target_sizes):
    def forward(self, outputs, orig_target_sizes: torch.Tensor):
        logits, boxes = outputs['pred_logits'], outputs['pred_boxes']
        mask_pred = outputs.get('pred_masks', None)
        coarse_logits = outputs.get('pred_coarse_logits', None)

        # orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)

        bbox_pred = torchvision.ops.box_convert(boxes, in_fmt='cxcywh', out_fmt='xyxy')
        bbox_pred *= orig_target_sizes.repeat(1, 2).unsqueeze(1)

        family_labels = family_scores = None

        if coarse_logits is not None:
            # One detection per query, with both a species label and a coarse label.
            # Rank by max(species_score, family_score) so a high coarse score still keeps the box.
            # Visualization (torch_inf) hides the species line when the coarse class is in
            # hierarchy.json leaf_classes; tensors here still keep both heads for eval.
            if self.use_focal_loss:
                species_prob = F.sigmoid(logits)
                family_prob = F.sigmoid(coarse_logits)
            else:
                species_prob = F.softmax(logits, dim=-1)
                if species_prob.shape[-1] == self.num_classes + 1:
                    species_prob = species_prob[:, :, :-1]
                family_prob = F.softmax(coarse_logits, dim=-1)
            family_scores, family_labels = family_prob.max(dim=-1)
            if self.openset_enabled:
                # Do not wait for argmax to land on the fallback class. Mask it,
                # then keep a known species only when it clears known_species_thresh
                # and agrees with the predicted coarse class.
                from .openset import apply_known_species_decision
                labels, species_scores, _accepted = apply_known_species_decision(
                    species_prob,
                    family_labels,
                    self.fallback_species_ids,
                    self.species_to_family,
                    self.known_species_thresh,
                )
            else:
                species_scores, labels = species_prob.max(dim=-1)
            rank_scores = torch.maximum(species_scores, family_scores)
            k = min(self.num_top_queries, rank_scores.shape[1])
            _, index = torch.topk(rank_scores, k, dim=-1)
            scores = species_scores.gather(dim=1, index=index)
            labels = labels.gather(dim=1, index=index)
            family_scores = family_scores.gather(dim=1, index=index)
            family_labels = family_labels.gather(dim=1, index=index)
            boxes = bbox_pred.gather(dim=1, index=index.unsqueeze(-1).repeat(1, 1, bbox_pred.shape[-1]))
            masks = mask_pred.gather(dim=1, index=index.unsqueeze(-1).unsqueeze(-1).repeat(1, 1, mask_pred.shape[-2],
                                                                                           mask_pred.shape[-1])) if mask_pred is not None else None

        elif self.use_focal_loss:
            scores = F.sigmoid(logits)
            scores, index = torch.topk(scores.flatten(1), self.num_top_queries, dim=-1)
            # labels = index % self.num_classes
            labels = mod(index, self.num_classes)
            index = index // self.num_classes
            boxes = bbox_pred.gather(dim=1, index=index.unsqueeze(-1).repeat(1, 1, bbox_pred.shape[-1]))
            masks = mask_pred.gather(dim=1, index=index.unsqueeze(-1).unsqueeze(-1).repeat(1, 1, mask_pred.shape[-2], 
                                                                                           mask_pred.shape[-1])) if mask_pred is not None else None

        else:
            scores = F.softmax(logits)[:, :, :-1]
            scores, labels = scores.max(dim=-1)
            if scores.shape[1] > self.num_top_queries:
                scores, index = torch.topk(scores, self.num_top_queries, dim=-1)
                labels = torch.gather(labels, dim=1, index=index)
                boxes = torch.gather(boxes, dim=1, index=index.unsqueeze(-1).tile(1, 1, boxes.shape[-1]))
            else:
                boxes = bbox_pred
            masks = mask_pred

        if self.deploy_mode:
            if family_labels is not None:
                if mask_pred is not None:
                    return labels, boxes, scores, family_labels, family_scores, masks
                return labels, boxes, scores, family_labels, family_scores
            if mask_pred is not None:
                return labels, boxes, scores, masks
            return labels, boxes, scores

        if self.remap_mscoco_category:
            from ..data.dataset import mscoco_label2category
            labels = torch.tensor([mscoco_label2category[int(x.item())] for x in labels.flatten()])\
                .to(boxes.device).reshape(labels.shape)

        results = []
        if mask_pred is not None:
            for i, (s, l, b, m) in enumerate(zip(scores, labels, boxes, masks)):
                res = {'scores': s, 'labels': l, 'boxes': b}
                if family_labels is not None:
                    res['family_labels'] = family_labels[i]
                    res['family_scores'] = family_scores[i]
                w, h = orig_target_sizes[i].tolist()
                m = F.interpolate(m.unsqueeze(1), size=(int(h), int(w)), mode='bilinear', align_corners=False)
                res['masks'] = m > 0.0
                results.append(res)
        else:
            for i, (s, l, b) in enumerate(zip(scores, labels, boxes)):
                res = {'scores': s, 'labels': l, 'boxes': b}
                if family_labels is not None:
                    res['family_labels'] = family_labels[i]
                    res['family_scores'] = family_scores[i]
                results.append(res)

        return results


    def deploy(self, ):
        self.eval()
        self.deploy_mode = True
        return self
