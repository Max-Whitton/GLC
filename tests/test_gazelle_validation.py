import numpy as np
import torch

from slowfast.config.defaults import get_cfg
from slowfast.utils import gazelle_validation as validation

import json
import pickle
import pytest
from pathlib import Path
from types import SimpleNamespace

LOAD_SHARED = validation.load_shared


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    cfg = get_cfg()
    cfg.TRAIN.DATASET = "gazelle"
    cfg.DATA.NUM_FRAMES = 64
    cfg.DATA.SAMPLING_RATE = 1
    cfg.DATA.TEST_CROP_SIZE = 256
    cfg.TRAIN.BATCH_SIZE = 2
    cfg.TRAIN.MIXED_PRECISION = False
    cfg.NUM_GPUS = 0
    cfg.DATA_LOADER.NUM_WORKERS = 0
    cfg.OUTPUT_DIR = str(tmp_path / "out")
    cfg.GAZELLE.INDEX_DIR = str(tmp_path)
    cfg.GAZELLE.ANNOTATIONS_DIR = str(tmp_path)
    cfg.GAZELLE.VAL_SPLITS = ["val_chunk", "val_kid", "val_exp"]
    gaze = np.tile([0.5, 0.5], (223, 1))
    gaze[10] = np.nan
    gaze[11] = [1, 0.5]
    index = dict(
        seg_start=np.array([0, 96, 160]), seg_len=np.array([96, 64, 63]),
        seg_tar=np.array([0, 0, 0]), seg_expt=np.array([1, 1, 1]),
        tar_hw=np.array([[480, 640]]), tar_path=np.array(["frames/child.tar"]),
        frame_num=np.arange(223), gaze=gaze,
    )
    for split in cfg.GAZELLE.VAL_SPLITS:
        np.savez(tmp_path / f"{split}.npz", **index)
        (tmp_path / f"{split}.json").write_text(json.dumps([{
            "expt_id": 1, "subject_dir": "child",
            "frames": [{"frame_num": i, "roi_bbox": [0.5, 0.5, 0.6, 0.6]} for i in range(223)],
        }]))
    monkeypatch.setattr(validation, "Gazelle", lambda *args, **kwargs: SimpleNamespace(
        _tar_paths=["unused.tar"],
        _read_frame=lambda *args: np.zeros((4, 4, 3), np.uint8),
    ))
    shared = validation.load_shared(validation.WORKSPACE / "evaluation")
    shared[0].DEFAULT_THRESHOLDS = np.array([0, 0.01, 0.5, 1])
    shared[2].preprocess_frames = lambda frames, cfg: [torch.zeros(3, len(frames), 1, 1)]
    monkeypatch.setattr(validation, "load_shared", lambda directory: shared)
    return cfg


def test_windows_shard_whole_sequences_without_padding(fixture, monkeypatch):
    monkeypatch.setattr(validation.du, "get_world_size", lambda: 3)
    records = []
    for rank in range(3):
        monkeypatch.setattr(validation.du, "get_rank", lambda: rank)
        dataset = validation.ValidationWindows(fixture, "val_chunk")
        records.append(dataset.records)
    assert records == [[(0, 0, 0, 2), (0, 32, 1, 2)], [(1, 0, 0, 1)], []]
    fixture.DATA.NUM_FRAMES = 8
    with pytest.raises(ValueError, match="64 frames"):
        validation.ValidationWindows(fixture, "val_chunk")


def test_windows_pickle_for_spawned_workers(fixture, monkeypatch):
    dataset = validation.ValidationWindows(fixture, "val_chunk")
    dataset.dataset = None
    fixture.GAZELLE.EVALUATION_DIR = str(validation.WORKSPACE / "evaluation")
    monkeypatch.setattr(validation, "load_shared", LOAD_SHARED)
    restored = pickle.loads(pickle.dumps(dataset))
    assert restored.records == dataset.records
    assert list(restored.windowing.window_starts(96)) == [0, 32]
    assert callable(restored.metrics.gaze_validity) and callable(restored.adapter.preprocess_frames)


def test_bounded_preprocessing_matches_full_clip_preprocessing():
    cfg = get_cfg()
    cfg.DATA.TEST_CROP_SIZE = 256
    _, _, adapter = validation.load_shared(validation.WORKSPACE / "evaluation")
    frames = np.random.default_rng(0).integers(0, 256, (64, 8, 12, 3), dtype=np.uint8)
    dataset = validation.ValidationWindows.__new__(validation.ValidationWindows)
    dataset.cfg, dataset.adapter = cfg, adapter
    dataset.records = [(0, 0, 0, 1)]
    dataset.index = {"seg_tar": np.array([0]), "seg_start": np.array([0])}
    dataset.dataset = SimpleNamespace(
        _tar_paths=["unused"], _read_frame=lambda tar, index, flag: frames[index],
    )
    actual, item = dataset[0]
    expected = adapter.preprocess_frames(list(frames), cfg)[0]
    assert item == 0 and actual.shape == (3, 64, 256, 256)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_distributed_validation_with_uneven_and_empty_shards(fixture):
    torch.set_num_threads(1)

    def worker(rank):
        torch.distributed.init_process_group(
            "gloo", init_method=f"file://{fixture.GAZELLE.INDEX_DIR}/rendezvous",
            rank=rank, world_size=3,
        )
        try:
            class Model(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.register_buffer("offset", torch.tensor(float(rank)))

                def forward(self, inputs):
                    assert self.offset.item() == 0
                    logits = torch.zeros(len(inputs[0]), 1, 64, 64, 64)
                    logits[:, :, :, 32, 32] = 20
                    return logits

            loader, _ = validation.build_validation(fixture)["val_exp"]
            result = validation.evaluate(loader, Model(), 0, fixture, None)
            assert result["retained_frames"] == 160
            assert result["heatmap"]["frames"] == 158
            assert result["points"]["bbox"]["count"] == 160
        finally:
            torch.distributed.destroy_process_group()

    torch.multiprocessing.start_processes(worker, nprocs=3, start_method="fork")


@pytest.mark.parametrize("batch_size", [1, 2])
def test_evaluation_scores_every_blended_frame_once(fixture, monkeypatch, batch_size):
    from tools.train_gaze_net import build_val, eval_epoch

    fixture.TRAIN.BATCH_SIZE = batch_size
    splits = build_val(fixture)
    assert set(splits) == {"val_chunk", "val_kid", "val_exp"}
    dataset_loader, meter = splits["val_chunk"]
    metric = dataset_loader.dataset.metrics
    updates = []
    original = validation.ValidationMetrics.update

    def capture(self, segment, positions, maps):
        updates.append((segment, positions.copy(), maps.copy()))
        original(self, segment, positions, maps)

    monkeypatch.setattr(validation.ValidationMetrics, "update", capture)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.window = 0

        def forward(self, inputs):
            logits = torch.full((len(inputs[0]), 1, 64, 64, 64), -30.0)
            for row in range(len(inputs[0])):
                column = 16 if self.window == 1 else 32
                logits[row, :, :, 32, column] = 30
                self.window += 1
            return logits

    # DDP wrappers must not participate in unequal-length validation forwards.
    class Wrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.module = Model()

        def forward(self, inputs):
            raise AssertionError("wrapper forward must not be called")

    scalars = []
    writer = SimpleNamespace(add_scalars=lambda values, **kwargs: scalars.append(values))
    wandb_logs = []
    wandb_run = SimpleNamespace(log=lambda values: wandb_logs.append(values))
    stats = eval_epoch(dataset_loader, Wrapper(), meter, 0, fixture, writer, wandb_run)
    assert stats["retained_frames"] == 160
    assert stats["heatmap"]["frames"] == 158
    assert stats["points"]["distance"]["count"] == 158
    assert stats["points"]["bbox"]["count"] == 160
    assert stats["points"]["angular"]["count"] == 158
    assert stats["auc_judd"]["count"] == 158
    for segment, length in [(0, 96), (1, 64)]:
        positions = np.concatenate([row[1] for row in updates if row[0] == segment])
        np.testing.assert_array_equal(positions, np.arange(length))
    maps = np.concatenate([row[2] for row in updates])
    np.testing.assert_allclose(maps[32:64, 32, 16], np.arange(1, 33) / 33)
    np.testing.assert_allclose(maps.sum((-2, -1)), 1)
    gaze = np.tile([0.5, 0.5], (160, 1))
    valid = np.ones(160, dtype=bool)
    valid[10:12] = False
    expected = metric.heatmap_metrics(
        metric.minmax_scores(maps), metric.target_heatmaps(gaze, valid), valid_mask=valid,
    )
    for key in ("f1", "recall", "precision", "accuracy", "roc_auc", "threshold"):
        assert stats["heatmap"][key] == pytest.approx(expected[key])
    assert scalars and "Val/val_chunk/auc_judd" in scalars[0]
    assert not any("fixation" in key for key in scalars[0])
    assert wandb_logs[0]["val_chunk/f1"] == stats["heatmap"]["f1"]
    assert wandb_logs[0]["val_chunk/auc_judd"] == stats["auc_judd"]["auc_judd"]
    assert wandb_logs[0]["val_chunk/gaze_valid_frames"] == 158
    assert wandb_logs[0]["val_chunk/epoch"] == 1
    assert not any("fixation" in key for key in wandb_logs[0])
    report = Path(fixture.OUTPUT_DIR) / "validation/val_chunk/epoch_001.json"
    assert json.loads(report.read_text())["retained_frames"] == 160


def test_uneven_shard_stats_and_unknown_fov_are_explicit(fixture):
    dataset = validation.ValidationWindows(fixture, "val_chunk")
    scorer = validation.ValidationMetrics(dataset)
    dataset.index["tar_hw"][:] = [123, 321]
    maps = dataset.metrics.target_heatmaps(np.array([[0.5, 0.5]]), np.array([True]))
    scorer.update(0, np.array([0]), maps)
    first = scorer.state()
    empty = {"heatmap": None, "judd": None, "points": {},
             "frames": 0, "fallback": 0, "skipped_angular": 0}
    stats = scorer.summarize([first, empty, first])
    assert stats["heatmap"]["frames"] == 2
    assert stats["retained_frames"] == 2
    assert stats["skipped_unknown_fov_frames"] == 2
    assert stats["points"]["angular"]["aae_deg"] is None
    assert stats["points"]["angular"]["count"] == 0
