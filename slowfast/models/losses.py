#!/usr/bin/env python3
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.

"""Loss functions."""
import torch
import torch.nn as nn
import torch.nn.functional as F

import ipdb
from typing import Tuple


def masked_fixation_bce(
    logits: torch.Tensor, targets: torch.Tensor, pos_weight: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return BCE scaled for DDP's global valid-frame mean, and global label count."""
    if logits.shape != targets.shape:
        raise ValueError(f"Fixation shape mismatch: logits {logits.shape}, targets {targets.shape}")
    if not ((targets == -1) | (targets == 0) | (targets == 1)).all():
        raise ValueError("Fixation targets must be -1 (unknown), 0, or 1")
    valid = targets >= 0
    count = valid.sum()
    world_size = 1
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        world_size = torch.distributed.get_world_size()
        torch.distributed.all_reduce(count)
    # Empty selection still connects the head to backward on ranks without labels.
    loss_sum = F.binary_cross_entropy_with_logits(
        logits.float()[valid], targets.float()[valid],
        pos_weight=logits.new_tensor(pos_weight, dtype=torch.float32), reduction="sum",
    )
    return loss_sum * world_size / count.clamp(min=1), count


class SoftTargetCrossEntropy(nn.Module):
    """
    Cross entropy loss with soft target.
    """

    def __init__(self, reduction="mean"):
        """
        Args:
            reduction (str): specifies reduction to apply to the output. It can be
                "mean" (default) or "none".
        """
        super(SoftTargetCrossEntropy, self).__init__()
        self.reduction = reduction

    def forward(self, x, y):
        loss = torch.sum(-y * F.log_softmax(x, dim=-1), dim=-1)
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "none":
            return loss
        else:
            raise NotImplementedError


class WeightedBCEWithLogitsLoss(nn.Module):
    def __init__(self, reduction='mean'):
        super(WeightedBCEWithLogitsLoss, self).__init__()
        self.reduction = reduction

    def forward(self, x, y):
        ipdb.set_trace()
        loss = - (5 * y * F.logsigmoid(x) + (1 - y) * torch.log(1 - torch.sigmoid(x)))
        ipdb.set_trace()
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'none':
            return loss
        else:
            raise NotImplementedError


class KLDiv(nn.Module):
    """
      KL divergence for 3D attention maps
    """
    def __init__(self):
        super(KLDiv, self).__init__()
        self.register_buffer('norm_scalar', torch.tensor(1, dtype=torch.float32))

    def forward(self, pred, target=None, mask=None):
        """
        mask (optional): N x T bool, frames that count towards the loss. The
            loss is the mean over masked-in frames (all frames if None).
        """
        # get output shape
        batch_size, T = pred.shape[0], pred.shape[2]
        H, W = pred.shape[3], pred.shape[4]

        # N T HW
        atten_map = pred.view(batch_size, T, -1)
        log_atten_map = torch.log(atten_map + 1e-10)

        if target is None:
            # uniform prior: this is really just neg entropy
            # we keep the loss scale the same here
            log_q = torch.log(self.norm_scalar / float(H * W))
            # \sum p logp - log(1/hw) -> N T
            kl_losses = (atten_map * log_atten_map).sum(dim=-1) - log_q
        else:
            log_q = torch.log(target.view(batch_size, T, -1) + 1e-10)
            # \sum p logp - \sum p logq -> N T
            kl_losses = (atten_map * log_atten_map).sum(dim=-1) - (atten_map * log_q).sum(dim=-1)
        if mask is not None:
            mask = mask.to(kl_losses.dtype)
            return (kl_losses * mask).sum() / (mask.sum().clamp(min=1) * torch.log(self.norm_scalar * H * W))
        # N T -> N
        norm_scalar = T * torch.log(self.norm_scalar * H * W)
        kl_losses = kl_losses.sum(dim=-1) / norm_scalar
        kl_loss = kl_losses.mean()
        return kl_loss


_LOSSES = {
    "cross_entropy": nn.CrossEntropyLoss,
    "bce": nn.BCELoss,
    "bce_logit": nn.BCEWithLogitsLoss,
    "soft_cross_entropy": SoftTargetCrossEntropy,
    "kldiv": KLDiv
}


def get_loss_func(loss_name):
    """
    Retrieve the loss given the loss name.
    Args (int):
        loss_name: the name of the loss to use.
    """
    if loss_name not in _LOSSES.keys():
        raise NotImplementedError("Loss {} is not supported".format(loss_name))
    return _LOSSES[loss_name]
