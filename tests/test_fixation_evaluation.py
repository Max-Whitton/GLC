import numpy as np
import pandas as pd
import torch

from slowfast.config.defaults import get_cfg
from slowfast.datasets.gazelle import Gazelle
from slowfast.utils import checkpoint as cu
from slowfast.utils.fixation_metrics import FixationMeter
from slowfast.utils.meters import TestGazeMeter as GazeMeter

import json
import pytest
from pathlib import Path
from test_fixation import indexed_cfg, small_glc  # noqa: F401
from tools import gazelle_predict as prediction
from tools import test_gaze_net as evaluation
from types import SimpleNamespace


def test_fixation_metrics_pool_frames_ignore_unknown_and_deduplicate_clips():
    meter = FixationMeter()
    meter.update(
        torch.tensor([[2.0, -2.0, 0.0, float("nan")], [-1.0, 1.0, 1.0, -1.0]]),
        torch.tensor([[1, 0, 0, -1], [1, 1, 1, 0]]),
        torch.tensor([7, 8]),
    )
    meter.update(torch.zeros(1, 4), torch.ones(1, 4), torch.tensor([7]))
    result = meter.summarize()
    assert (result["tp"], result["tn"], result["fp"], result["fn"]) == (3, 2, 1, 1)
    assert result["frames"] == 7 and result["ignored_frames"] == 1
    assert result["precision"] == result["recall"] == result["f1"] == pytest.approx(0.75)
    assert result["accuracy"] == pytest.approx(5 / 7)
    assert result["specificity"] == pytest.approx(2 / 3)
    assert result["balanced_accuracy"] == pytest.approx((0.75 + 2 / 3) / 2)


def test_blended_probability_metrics_share_threshold_mask_and_merge_rules():
    first = FixationMeter()
    first.update_probabilities(
        torch.tensor([0.5, 0.499, float("nan")]), torch.tensor([1, 0, -1]),
    )
    merged = FixationMeter()
    merged.merge(first.state())
    merged.update(torch.tensor([[-1.0]]), torch.tensor([[1]]), torch.tensor([0]))
    result = merged.summarize()
    assert (result["tp"], result["tn"], result["fp"], result["fn"]) == (1, 1, 0, 1)
    assert result["frames"] == 3 and result["ignored_frames"] == 1
    assert result["f1"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan")])
def test_fixation_probability_metrics_reject_invalid_scores(value):
    with pytest.raises(ValueError):
        FixationMeter().update_probabilities(torch.tensor([value]), torch.tensor([1]))


@pytest.mark.parametrize("targets", [[0, 0], [1, 1]])
def test_single_class_metrics_are_finite(targets):
    meter = FixationMeter()
    meter.update(torch.full((1, 2), -1.0), torch.tensor([targets]), torch.tensor([0]))
    result = meter.summarize()
    assert result["balanced_accuracy"] is None
    assert result["precision"] == result["recall"] == result["f1"] == 0
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("failure", ["shape", "target", "nan", "empty"])
def test_invalid_fixation_evaluation_is_explicit(failure):
    meter = FixationMeter()
    logits, targets = torch.zeros(1, 2), torch.tensor([[1, 0]])
    if failure == "shape":
        logits = torch.zeros(1, 3)
    elif failure == "target":
        targets[0, 0] = 2
    elif failure == "nan":
        logits[0, 0] = float("nan")
    else:
        targets[:] = -1
    with pytest.raises(ValueError):
        meter.update(logits, targets, torch.tensor([0]))
        meter.summarize()


def test_test_loader_exposes_fixation_without_changing_validation(indexed_cfg, monkeypatch):
    cfg, index = indexed_cfg
    np.savez(Path(cfg.GAZELLE.INDEX_DIR) / "val_kid.npz", **index)
    cfg.GAZELLE.TEST_SPLIT = "val_kid"
    monkeypatch.setattr(Gazelle, "_read_frame", lambda *args: np.zeros((16, 16, 3), np.uint8))
    dataset = Gazelle(cfg, "test")
    _, labels, _, _, meta = dataset[0]
    assert labels[:, 2].tolist() == [0, -1, -1, 0]
    assert meta["fixation"].tolist() == [0, 0, -1, 1]
    assert "fixation" not in Gazelle(cfg, "val", split_name="val_kid")[0][-1]
    index.pop("fixation")
    np.savez(Path(cfg.GAZELLE.INDEX_DIR) / "val_kid.npz", **index)
    with pytest.raises(ValueError, match="lacks fixation"):
        Gazelle(cfg, "test")
    cfg.FIXATION.ENABLE = False
    assert "fixation" not in Gazelle(cfg, "test")[0][-1]


@pytest.mark.parametrize("enabled", [False, True])
def test_cpu_evaluator_uses_both_heads_and_keeps_gaze_metrics(enabled):
    cfg = get_cfg()
    cfg.NUM_GPUS = 0
    cfg.TEST.DATASET = "gazelle"
    cfg.FIXATION.ENABLE = enabled
    model = small_glc(8, enabled=enabled).eval()
    model.classifier = torch.nn.Sequential(
        model.classifier, torch.nn.Upsample(size=(8, 64, 64), mode="trilinear"),
    )
    if enabled:
        with torch.no_grad():
            model.fixation_head.weight.zero_()
            model.fixation_head.bias.fill_(1)
    labels = torch.tensor([[[0.5, 0.5, 0]] * 8], dtype=torch.float32)
    labels[:, 1, 2] = -1
    targets = torch.tensor([[1, 0, -1, 0, 1, 0, 1, 0]])
    batch = ([torch.zeros(1, 3, 8, 4, 4)], labels, torch.ones(1, 8, 64, 64),
             torch.tensor([0]), {"fixation": targets})
    meter = GazeMeter(1, 1, 1, 1, "gazelle")
    evaluation.perform_test([batch], model, meter, cfg)
    assert len(meter.preds) == 1
    assert torch.isfinite(meter.preds[0]).all()
    if enabled:
        result = meter.stats["fixation"]
        assert result["frames"] == 7 and result["ignored_frames"] == 1
        assert result["tp"] == 3 and result["fp"] == 4
        assert result["precision"] == pytest.approx(3 / 7)
        assert result["recall"] == 1
        assert result["f1"] == pytest.approx(0.6)
    else:
        assert "fixation" not in meter.stats


def test_distributed_gather_includes_fixation_and_drops_padding(monkeypatch):
    cfg = get_cfg()
    cfg.NUM_GPUS = 2
    cfg.TEST.DATASET = "gazelle"
    cfg.FIXATION.ENABLE = True
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, **kwargs: self)
    calls = []

    def gather(tensors):
        calls.append(len(tensors))
        return [torch.cat([tensor, tensor]) for tensor in tensors]

    monkeypatch.setattr(evaluation.du, "all_gather", gather)

    class Model(torch.nn.Module):
        def forward(self, inputs, return_fixation=False):
            assert return_fixation
            return {"heatmaps": torch.zeros(1, 1, 2, 64, 64),
                    "fixation_logits": torch.tensor([[1.0, -1.0]])}

    batch = ([torch.zeros(1, 3, 2, 4, 4)], torch.tensor([[[0.5, 0.5, 0]] * 2]),
             torch.ones(1, 2, 64, 64), torch.tensor([0]), {"fixation": torch.tensor([[1, 0]])})
    meter = GazeMeter(1, 1, 1, 1, "gazelle")
    evaluation.perform_test([batch], Model(), meter, cfg)
    assert calls == [4, 2]
    assert meter.stats["fixation"]["frames"] == 2
    assert meter.stats["fixation"]["f1"] == 1


@pytest.mark.parametrize("failure", ["missing", "shape", "no_checkpoint", None])
def test_evaluation_requires_checkpoint_fixation_head(tmp_path, failure):
    cfg = get_cfg()
    cfg.NUM_GPUS = 0
    cfg.FIXATION.ENABLE = True
    model = small_glc(8)
    state = model.state_dict()
    if failure == "missing":
        state.pop("fixation_head.weight")
    elif failure == "shape":
        state["fixation_head.weight"] = torch.zeros(2, 96)
    if failure != "no_checkpoint":
        cfg.TEST.CHECKPOINT_FILE_PATH = str(tmp_path / "model.pyth")
        torch.save({"model_state": state}, cfg.TEST.CHECKPOINT_FILE_PATH)
    cfg.OUTPUT_DIR = str(tmp_path)
    if failure is not None:
        with pytest.raises(ValueError, match="checkpoint"):
            cu.load_test_checkpoint(cfg, model)
    else:
        cu.load_test_checkpoint(cfg, model)


def test_evaluator_writes_metrics_json(tmp_path, monkeypatch):
    cfg = get_cfg()
    cfg.NUM_GPUS = 0
    cfg.TEST.DATASET = "gazelle"
    cfg.TEST.NUM_ENSEMBLE_VIEWS = cfg.TEST.NUM_SPATIAL_CROPS = 1
    cfg.OUTPUT_DIR = str(tmp_path)
    cfg.LOG_MODEL_INFO = cfg.TENSORBOARD.ENABLE = False
    monkeypatch.setattr(evaluation, "build_model", lambda cfg: torch.nn.Identity())
    monkeypatch.setattr(evaluation.cu, "load_test_checkpoint", lambda *args: None)

    class Loader:
        dataset = SimpleNamespace(num_videos=1)

        def __len__(self):
            return 1

    monkeypatch.setattr(evaluation.loader, "construct_loader", lambda *args: Loader())
    expected = {"split": "test_final", "fixation": {"f1": 0.75}}
    monkeypatch.setattr(evaluation, "perform_test", lambda *args: SimpleNamespace(stats=expected))
    evaluation.test(cfg)
    assert json.loads((tmp_path / "metrics.json").read_text()) == expected


@pytest.mark.parametrize("enabled,rate", [(False, 1), (True, 1), (True, 2)])
def test_prediction_exports_fixation_with_sampled_frame_metrics(
    indexed_cfg, monkeypatch, tmp_path, enabled, rate,
):
    cfg, index = indexed_cfg
    cfg.FIXATION.ENABLE = enabled
    cfg.DATA.SAMPLING_RATE = rate
    cfg.TRAIN.MIXED_PRECISION = False
    cfg.TEST.BATCH_SIZE = 2
    np.savez(Path(cfg.GAZELLE.INDEX_DIR) / "val_kid.npz", **index)
    monkeypatch.setattr(Gazelle, "_read_frame", lambda *args: np.zeros((16, 16, 3), np.uint8))
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, **kwargs: self)
    monkeypatch.setattr(prediction, "GazeEvalMeter", lambda *args: SimpleNamespace(
        update_stats=lambda *args, **kwargs: None, get_epoch_stats=lambda: {"f1": 0.25},
    ))

    class Model(torch.nn.Module):
        def forward(self, inputs, return_fixation=False):
            assert return_fixation == enabled
            heatmaps = torch.zeros(len(inputs[0]), 1, 4, 4, 4)
            if return_fixation:
                return {
                    "heatmaps": heatmaps,
                    "fixation_logits": torch.tensor([[-2.0, 2.0, -2.0, 2.0]]).expand(len(inputs[0]), -1),
                }
            return heatmaps

    output = tmp_path / "predictions"
    result = prediction.predict_split(
        cfg, Model(), "val_kid", str(output), num_workers=0, interp_span=True,
    )
    rows = pd.read_csv(output / "frames.csv.gz")
    assert result["all"] == {"f1": 0.25}
    assert json.loads((output / "metrics.json").read_text()) == result
    if enabled:
        assert result["fixation"]["frames"] == (11 if rate == 1 else 3)
        frame_indices = rows["frame_num"].to_numpy() - 100
        np.testing.assert_array_equal(rows["fix_label"], index["fixation"][frame_indices])
        sampled_probabilities = torch.tensor([-2.0, 2.0, -2.0, 2.0]).sigmoid().numpy()
        offsets = torch.linspace(0, 4 * rate - 1, 4).long().numpy()
        expected = np.interp(np.arange(4 * rate), offsets, sampled_probabilities)
        for _, clip_rows in rows.groupby("clip"):
            np.testing.assert_allclose(clip_rows["pred_fix"], expected, atol=1e-5)
    else:
        assert "fixation" not in result
        assert "pred_fix" not in rows and "fix_label" not in rows
