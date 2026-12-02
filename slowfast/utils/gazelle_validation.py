"""Dense, sequence-sharded Gazelle validation using the workspace's shared metrics."""

import numpy as np
import cv2
import torch
from fvcore.common.config import CfgNode

import slowfast.utils.distributed as du
import slowfast.utils.logging as logging
import slowfast.visualization.wandb_vis as wb
from slowfast.datasets.gazelle import Gazelle
from slowfast.utils.fixation_metrics import FixationMeter
from slowfast.utils.utils import frame_softmax

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional, Tuple, Union

if TYPE_CHECKING:
    from slowfast.visualization.tensorboard_vis import TensorboardWriter

    from wandb.sdk.wandb_run import Run

logger = logging.get_logger(__name__)
WORKSPACE = Path(__file__).resolve().parents[3]


def load_shared(directory: Union[str, Path]) -> Tuple[ModuleType, ModuleType, ModuleType]:
    modules = []
    for name in ("metrics", "windowing", "glc_adapter"):
        path = Path(directory) / f"{name}.py"
        if not path.is_file():
            raise FileNotFoundError(f"Shared validation dependency missing: {path}")
        spec = importlib.util.spec_from_file_location(f"glc_validation_{name}", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load shared validation module: {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules.append(module)
    return modules[0], modules[1], modules[2]


class ValidationWindows(torch.utils.data.Dataset):
    def __init__(self, cfg: CfgNode, split: str) -> None:
        if (cfg.DATA.NUM_FRAMES, cfg.DATA.SAMPLING_RATE, cfg.DATA.TEST_CROP_SIZE) != (64, 1, 256):
            raise ValueError("Dense Gazelle validation requires 64 frames, rate 1 and crop size 256")
        self.cfg, self.split = cfg, split
        self._load_shared()
        self.dataset = Gazelle(cfg, "val", split_name=split)
        with np.load(Path(cfg.GAZELLE.INDEX_DIR) / f"{split}.npz", allow_pickle=False) as archive:
            self.index = {key: archive[key] for key in (
                "seg_start", "seg_len", "seg_tar", "seg_expt", "tar_hw",
                "tar_path", "frame_num", "gaze",
            )}
            if cfg.FIXATION.ENABLE:
                if "fixation" not in archive:
                    raise ValueError(
                        f"{split}.npz lacks fixation targets; rebuild with tools/gazelle_prep.py"
                    )
                fixation = archive["fixation"]
                if (fixation.shape != self.index["frame_num"].shape
                        or not np.isin(fixation, [-1, 0, 1]).all()):
                    raise ValueError(
                        f"{split}.npz: fixation must be frame-aligned with values -1, 0, 1"
                    )
                self.index["fixation"] = fixation.astype(np.int8)
        eligible = np.flatnonzero(self.index["seg_len"] >= 64)
        if cfg.FIXATION.ENABLE and not any(
            np.any(self.index["fixation"][
                self.index["seg_start"][segment]:
                self.index["seg_start"][segment] + self.windowing.retained_length(
                    int(self.index["seg_len"][segment])
                )
            ] >= 0)
            for segment in eligible
        ):
            raise ValueError(f"{split}.npz: no observed fixation labels in retained validation frames")
        self.selection = eligible[du.get_rank()::du.get_world_size()]
        self.records: List[Tuple[int, int, int, int]] = []
        for segment in self.selection:
            starts = self.windowing.window_starts(int(self.index["seg_len"][segment]))
            self.records.extend((int(segment), int(start), ordinal, len(starts))
                                for ordinal, start in enumerate(starts))

    def _load_shared(self) -> None:
        self.metrics, self.windowing, self.adapter = load_shared(
            self.cfg.GAZELLE.EVALUATION_DIR or WORKSPACE / "evaluation"
        )

    # Spawned DataLoader workers pickle the dataset; modules cannot be pickled.
    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        for name in ("metrics", "windowing", "adapter"):
            state.pop(name)
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._load_shared()

    def metadata(self, segment: int, positions: np.ndarray) -> Dict[str, np.ndarray]:
        indices = self.index["seg_start"][segment] + positions
        tar = self.index["seg_tar"][segment]
        gaze = self.index["gaze"][indices]
        result = {
            "indices": indices,
            "gaze": gaze,
            "gaze_valid": self.metrics.gaze_validity(gaze),
            "sizes": np.broadcast_to(self.index["tar_hw"][tar, ::-1], (len(indices), 2)),
            "experiments": np.full(len(indices), self.index["seg_expt"][segment]),
            "tar_ids": np.full(len(indices), tar),
            "frame_numbers": self.index["frame_num"][indices],
        }
        if "fixation" in self.index:
            result["fixation"] = self.index["fixation"][indices]
        return result

    def all_metadata(self) -> Iterator[Dict[str, np.ndarray]]:
        for segment in self.selection:
            length = self.windowing.retained_length(int(self.index["seg_len"][segment]))
            yield self.metadata(segment, np.arange(length))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, item: int) -> Tuple[torch.Tensor, int]:
        segment, start, _, _ = self.records[item]
        tar = self.dataset._tar_paths[self.index["seg_tar"][segment]]
        indices = self.index["seg_start"][segment] + start + np.arange(64)
        # Full-resolution float32 clips are too large to retain per data worker.
        frames = [
            self.adapter.preprocess_frames(
                [self.dataset._read_frame(tar, int(index), cv2.IMREAD_COLOR)], self.cfg
            )[0]
            for index in indices
        ]
        return torch.cat(frames, dim=1), item


class ValidationMetrics:
    POINT_NAMES = {
        "distance": "mean_px_err_norm", "distance_roi": "mean_px_err_norm",
        "bbox": "bbox_acc", "gt_bbox": "bbox_acc",
        "angular": "aae_deg", "angular_roi": "aae_deg",
    }

    def __init__(self, dataset: ValidationWindows) -> None:
        self.dataset = dataset
        self.metrics, self.adapter = dataset.metrics, dataset.adapter
        annotations = dataset.cfg.GAZELLE.ANNOTATIONS_DIR or WORKSPACE / "dataset" / "annotations"
        self.rois = self.adapter.load_rois(
            Path(annotations) / f"{dataset.split}.json", dataset.index, dataset.all_metadata()
        ) if len(dataset) else {}
        self.fov = self.adapter.read_fov_overrides(dataset.cfg.GAZELLE.FOV_JSON or None)
        self.heatmap: Optional[Dict[str, Any]] = None
        self.judd: Optional[Dict[str, Any]] = None
        self.points: Dict[str, Any] = {}
        self.fixation = FixationMeter() if dataset.cfg.FIXATION.ENABLE else None
        self.frames, self.fallback, self.skipped_angular = 0, 0, 0

    def update(
        self, segment: int, positions: np.ndarray, maps: np.ndarray,
        fixation_probabilities: Optional[np.ndarray] = None,
    ) -> None:
        meta = self.dataset.metadata(segment, positions)
        if self.fixation is not None:
            if fixation_probabilities is None:
                raise ValueError("Fixation validation requires blended per-frame probabilities")
            self.fixation.update_probabilities(
                torch.from_numpy(fixation_probabilities), torch.from_numpy(meta["fixation"])
            )
        valid, gaze = meta["gaze_valid"], meta["gaze"]
        metric = self.metrics
        targets = metric.target_heatmaps(gaze, valid)
        self.heatmap = metric.merge_heatmap_stats(self.heatmap, metric.heatmap_metrics(
            metric.minmax_scores(maps), targets, valid_mask=valid, return_stats=True
        ))
        self.judd = metric.merge_mean_results(self.judd, metric.auc_judd(
            maps, metric.fixation_maps(gaze, valid), valid_mask=valid
        ), "auc_judd")
        com, info = metric.heatmap_to_points(maps, zero_mass="center", return_info=True)
        argmax = metric.heatmap_to_points(maps, method="argmax", cell_center_offset=0.5)
        boxes, roi_valid = self.adapter.roi_batch(meta, self.dataset.index, self.rois)
        both = valid & roi_valid
        results = {
            "distance": metric.normalized_pixel_distance(com, gaze, valid_mask=valid),
            "distance_roi": metric.normalized_pixel_distance(com, gaze, valid_mask=both),
            "bbox": metric.bbox_accuracy(argmax, boxes, valid_mask=roi_valid),
            "gt_bbox": metric.bbox_accuracy(gaze, boxes, valid_mask=both),
        }
        known = self.adapter.known_fov_mask(meta["sizes"], self.fov)
        focal = self.adapter.focal_lengths(meta["sizes"][known], self.fov)
        for name, mask in (("angular", valid), ("angular_roi", both)):
            results[name] = metric.angular_error(
                com[known], gaze[known], image_sizes=meta["sizes"][known],
                focal_lengths=focal, valid_mask=mask[known],
            )
        for name, result in results.items():
            self.points[name] = metric.merge_mean_results(
                self.points.get(name), result, self.POINT_NAMES[name]
            )
        self.frames += len(positions)
        self.fallback += info["zero_mass_fallback_frames"]
        self.skipped_angular += int((valid & ~known).sum())

    def state(self) -> Dict[str, Any]:
        return {
            "heatmap": self.heatmap, "judd": self.judd, "points": self.points,
            "frames": self.frames, "fallback": self.fallback,
            "skipped_angular": self.skipped_angular,
            "fixation": self.fixation.state() if self.fixation is not None else None,
        }

    def summarize(self, states: List[Dict[str, Any]]) -> Dict[str, Any]:
        metric = self.metrics
        heatmap: Optional[Dict[str, Any]] = None
        judd: Optional[Dict[str, Any]] = None
        points: Dict[str, Any] = {}
        fixation = FixationMeter() if self.fixation is not None else None
        for state in states:
            if fixation is not None:
                fixation.merge(state["fixation"])
            if state["heatmap"] is not None:
                heatmap = metric.merge_heatmap_stats(heatmap, state["heatmap"])
                judd = metric.merge_mean_results(judd, state["judd"], "auc_judd")
                for name, result in state["points"].items():
                    points[name] = metric.merge_mean_results(
                        points.get(name), result, self.POINT_NAMES[name]
                    )
        if heatmap is None or not heatmap["frames"]:
            raise ValueError(f"Validation split {self.dataset.split} has no valid gaze frames")
        result = metric.finalize_heatmap_stats(heatmap)
        stats = {
            "heatmap": {key: value for key, value in result.items() if key not in ("curves", "roc")},
            "auc_judd": judd, "points": points,
            "retained_frames": sum(state["frames"] for state in states),
            "zero_mass_fallback_frames": sum(state["fallback"] for state in states),
            "skipped_unknown_fov_frames": sum(state["skipped_angular"] for state in states),
        }
        if fixation is not None:
            stats["fixation"] = fixation.summarize()
        return stats


def build_validation(cfg: CfgNode) -> Dict[str, Tuple[torch.utils.data.DataLoader, None]]:
    result = {}
    for split in cfg.GAZELLE.VAL_SPLITS:
        dataset = ValidationWindows(cfg, split)
        result[split] = torch.utils.data.DataLoader(
            dataset, batch_size=cfg.TRAIN.BATCH_SIZE // max(1, cfg.NUM_GPUS),
            shuffle=False, num_workers=cfg.DATA_LOADER.NUM_WORKERS,
            pin_memory=cfg.DATA_LOADER.PIN_MEMORY,
        ), None
    return result


@torch.no_grad()
def evaluate(
    loader: torch.utils.data.DataLoader,
    model: torch.nn.Module,
    epoch: int,
    cfg: CfgNode,
    writer: Optional["TensorboardWriter"],
    wandb_run: Optional["Run"] = None,
) -> Dict[str, Any]:
    dataset = loader.dataset
    if not isinstance(dataset, ValidationWindows):
        raise TypeError("Dense validation requires a ValidationWindows dataset")
    scorer = ValidationMetrics(dataset)
    model.eval()
    network = getattr(model, "module", model)
    if not isinstance(network, torch.nn.Module):
        raise TypeError("Validation requires a PyTorch model")
    # Unequal sequence shards cannot use DDP forward collectives. Synchronize
    # buffers once, then forward the underlying model independently on each rank.
    if du.get_world_size() > 1:
        for buffer in network.buffers():
            torch.distributed.broadcast(buffer, src=0)
    accumulator, current, next_position = None, None, 0
    fixation_accumulator = None
    for iteration, (inputs, items) in enumerate(loader):
        if cfg.NUM_GPUS:
            inputs = inputs.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype={"float16": torch.float16, "bfloat16": torch.bfloat16}[
            cfg.TRAIN.MIXED_PRECISION_DTYPE
        ], enabled=cfg.TRAIN.MIXED_PRECISION and cfg.NUM_GPUS > 0):
            if cfg.FIXATION.ENABLE:
                outputs = network([inputs], return_fixation=True)
                logits = outputs["heatmaps"]
                fixation_logits = outputs["fixation_logits"].float()
                if fixation_logits.shape != (len(items), 64):
                    raise ValueError(
                        f"Dense validation expected [B,64] fixation logits, got {fixation_logits.shape}"
                    )
                if not torch.isfinite(fixation_logits).all():
                    raise ValueError("Non-finite fixation logits during validation")
                fixation_probabilities = fixation_logits.sigmoid().cpu().numpy()
            else:
                logits = network([inputs])
        maps = frame_softmax(logits.float(), temperature=2)[:, 0].cpu().numpy()
        if maps.shape != (len(items), 64, 64, 64):
            raise ValueError(f"Dense validation expected [B,64,64,64] maps, got {maps.shape}")
        for row, (item, values) in enumerate(zip(items.tolist(), maps)):
            segment, start, ordinal, count = dataset.records[item]
            if segment != current:
                if accumulator is not None:
                    raise ValueError("Validation sequence changed before final window")
                current, next_position = segment, 0
                accumulator = dataset.windowing.WindowAccumulator()
                if cfg.FIXATION.ENABLE:
                    fixation_accumulator = dataset.windowing.WindowAccumulator()
            if accumulator is None:
                raise ValueError("Validation window has no active sequence accumulator")
            indices = start + np.arange(64)
            weights = dataset.windowing.window_weights(ordinal, count, np.arange(64))
            accumulator.add(indices, values, weights)
            last = ordinal + 1 == count
            positions, blended = accumulator.pop_before(start + (64 if last else 32))
            if not np.array_equal(positions, np.arange(next_position, positions[-1] + 1)):
                raise ValueError("Missing or duplicate finalized validation frames")
            if cfg.FIXATION.ENABLE:
                if fixation_accumulator is None:
                    raise ValueError("Validation window has no active fixation accumulator")
                fixation_accumulator.add(indices, fixation_probabilities[row], weights)
                fixation_positions, blended_fixation = fixation_accumulator.pop_before(
                    start + (64 if last else 32)
                )
                if not np.array_equal(fixation_positions, positions):
                    raise ValueError("Fixation and heatmap validation frames are misaligned")
                scorer.update(segment, positions, blended, blended_fixation)
            else:
                scorer.update(segment, positions, blended)
            next_position = int(positions[-1]) + 1
            if last:
                if next_position != dataset.windowing.retained_length(int(dataset.index["seg_len"][segment])):
                    raise ValueError("Validation did not cover the retained sequence")
                accumulator = None
                fixation_accumulator = None
        if du.is_root_proc() and (iteration + 1) % cfg.LOG_PERIOD == 0:
            logger.info(f"Validation {dataset.split}: {iteration + 1}/{len(loader)} batches")
    if accumulator is not None:
        raise ValueError("Incomplete validation sequence")
    states = du.all_gather_unaligned(scorer.state()) if du.get_world_size() > 1 else [scorer.state()]
    stats = scorer.summarize(states)
    if du.is_root_proc():
        logging.log_json_stats({"_type": "val_epoch", "split": dataset.split,
                                "epoch": epoch + 1, **stats})
        path = Path(cfg.OUTPUT_DIR) / "validation" / dataset.split
        path.mkdir(parents=True, exist_ok=True)
        with (path / f"epoch_{epoch + 1:03d}.json").open("w") as stream:
            json.dump(stats, stream, indent=2, allow_nan=False)
        if stats["skipped_unknown_fov_frames"]:
            logger.warning(f"{dataset.split}: angular scoring skipped "
                           f"{stats['skipped_unknown_fov_frames']} valid frames with unknown FOV")
        scalars = {key: stats["heatmap"][key] for key in (
            "f1", "precision", "recall", "accuracy", "roc_auc", "threshold"
        )}
        scalars["auc_judd"] = stats["auc_judd"]["auc_judd"]
        scalars.update({name: value[ValidationMetrics.POINT_NAMES[name]]
                        for name, value in stats["points"].items()})
        if cfg.FIXATION.ENABLE:
            scalars.update({f"fixation/{key}": value
                            for key, value in stats["fixation"].items()})
        if writer is not None:
            writer.add_scalars({f"Val/{dataset.split}/{key}": value
                                for key, value in scalars.items() if value is not None},
                               global_step=epoch)
        coverage = {
            key: stats[key] for key in (
                "retained_frames", "zero_mass_fallback_frames", "skipped_unknown_fov_frames"
            )
        }
        coverage["gaze_valid_frames"] = stats["heatmap"]["frames"]
        coverage.update({f"{name}_frames": value["count"] for name, value in stats["points"].items()})
        coverage.update({f"{name}_status": value["status"] for name, value in stats["points"].items()})
        wb.log_metrics(wandb_run, dataset.split, {**scalars, **coverage}, epoch + 1)
    return stats
