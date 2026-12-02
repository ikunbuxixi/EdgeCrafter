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


@register()
class PostProcessor(nn.Module):
    __share__ = [
        'num_classes',
        'use_focal_loss',
        'num_top_queries',
        'remap_mscoco_category'
    ]

    def __init__(
        self,
        num_classes=80,
        use_focal_loss=True,
        num_top_queries=300,
        remap_mscoco_category=False
    ) -> None:
        super().__init__()
        self.use_focal_loss = use_focal_loss
        self.num_top_queries = num_top_queries
        self.num_classes = int(num_classes)
        self.remap_mscoco_category = remap_mscoco_category
        self.deploy_mode = False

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
            species_scores, labels = species_prob.max(dim=-1)
            family_scores, family_labels = family_prob.max(dim=-1)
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
