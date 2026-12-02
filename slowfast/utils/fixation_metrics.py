"""Frame-level binary fixation metrics, independent of gaze availability."""

import torch

from typing import Dict, List, Set, TypedDict, Union


class FixationState(TypedDict):
    counts: List[int]
    ignored_frames: int


class FixationMeter:
    def __init__(self) -> None:
        self.counts = torch.zeros(4, dtype=torch.int64)
        self.ignored_frames = 0
        self.seen_clips: Set[int] = set()

    def update(
        self, logits: torch.Tensor, targets: torch.Tensor, clip_ids: torch.Tensor
    ) -> None:
        if logits.ndim != 2 or logits.shape != targets.shape:
            raise ValueError("Fixation logits and targets must have matching [B, T] shapes")
        if clip_ids.shape != (len(logits),):
            raise ValueError("Fixation clip IDs must have shape [B]")
        logits, targets, clip_ids = (
            value.detach().cpu() for value in (logits, targets, clip_ids)
        )
        valid = self._valid_targets(logits, targets)
        # DistributedSampler pads its final shard with repeated clips.
        for prediction, target, mask, clip_id in zip(logits, targets, valid, clip_ids.tolist()):
            if clip_id in self.seen_clips:
                continue
            self.seen_clips.add(clip_id)
            self._accumulate(prediction >= 0, target, mask)

    def update_probabilities(self, probabilities: torch.Tensor, targets: torch.Tensor) -> None:
        if probabilities.ndim != 1 or probabilities.shape != targets.shape:
            raise ValueError("Fixation probabilities and targets must have matching [T] shapes")
        probabilities, targets = probabilities.detach().cpu(), targets.detach().cpu()
        valid = self._valid_targets(probabilities, targets)
        if ((probabilities[valid] < 0) | (probabilities[valid] > 1)).any():
            raise ValueError("Fixation probabilities must be in [0, 1]")
        self._accumulate(probabilities >= 0.5, targets, valid)

    @staticmethod
    def _valid_targets(scores: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if not ((targets == -1) | (targets == 0) | (targets == 1)).all():
            raise ValueError("Fixation targets must contain only -1, 0, 1")
        valid = targets >= 0
        if not torch.isfinite(scores[valid]).all():
            raise ValueError("Non-finite fixation predictions on labelled frames")
        return valid

    def _accumulate(
        self, predictions: torch.Tensor, targets: torch.Tensor, valid: torch.Tensor
    ) -> None:
        self.ignored_frames += int((~valid).sum())
        encoded = 2 * targets[valid].long() + predictions[valid].long()
        self.counts += torch.bincount(encoded, minlength=4)

    def state(self) -> FixationState:
        return {"counts": self.counts.tolist(), "ignored_frames": self.ignored_frames}

    def merge(self, state: FixationState) -> None:
        """Merge counts from disjoint frame shards, including empty shards."""
        self.counts += torch.tensor(state["counts"], dtype=torch.int64)
        self.ignored_frames += state["ignored_frames"]

    def summarize(self) -> Dict[str, Union[int, float, None]]:
        tn, fp, fn, tp = self.counts.tolist()
        frames = tn + fp + fn + tp
        if not frames:
            raise ValueError("No observed fixation labels in evaluated frames")
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        specificity = tn / (tn + fp) if tn + fp else 0.0
        return {
            "threshold": 0.5,
            "frames": frames,
            "ignored_frames": self.ignored_frames,
            "positive_frames": tp + fn,
            "negative_frames": tn + fp,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            "accuracy": (tp + tn) / frames,
            "specificity": specificity,
            "balanced_accuracy": (recall + specificity) / 2 if tp + fn and tn + fp else None,
        }
