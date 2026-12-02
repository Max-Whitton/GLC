import numpy as np
import torch

from slowfast.config.defaults import assert_and_infer_cfg, get_cfg
from slowfast.datasets.gazelle import Gazelle
from slowfast.models.custom_video_model_builder import GLC_Gaze
from slowfast.models.glc_vjepa import GLC_VJEPA
from slowfast.models.lora import apply_lora
from slowfast.models.losses import masked_fixation_bce
from slowfast.utils import checkpoint as cu

import json
import pytest
from pathlib import Path
from tools.gazelle_prep import build_split
from types import SimpleNamespace


def annotations(tmp_path, frames):
    chunk = {
        "expt_id": 1, "subject_dir": "child", "trial_id": 1, "kid_id": 2,
        "frames": frames,
    }
    (tmp_path / "train.json").write_text(json.dumps([chunk]))
    numbers = np.arange(100, 112)
    tars = {"1/child": {
        "rel_path": "experiment_1/child.tar", "frame_num": numbers,
        "offset": numbers * 10, "nbytes": np.full(12, 10), "height": 16, "width": 16,
    }}
    return build_split("train", str(tmp_path), tars, 3, {})


def frame(number, fixation=1, gaze=True):
    return {
        "frame_num": number, "gaze_x": 8 if gaze else None,
        "gaze_y": 8 if gaze else None, "fixation": fixation,
    }


def test_preparation_preserves_alignment_gaps_and_legacy_gaze(tmp_path):
    frames = [frame(number, number % 2) for number in range(100, 112) if number != 105]
    frames[1] = frame(101, 0, gaze=False)
    frames[2] = frame(102, None, gaze=False)
    frames.append(frame(104, None))
    frames = frames[::-1]
    result, _ = annotations(tmp_path, frames)
    assert result["frame_num"].tolist() == list(range(100, 112))
    assert result["offset"].tolist() == (np.arange(100, 112) * 10).tolist()
    assert result["fixation"].tolist() == [0, 0, -1, 1, 0, -1, 0, 1, 0, 1, 0, 1]
    assert np.isnan(result["gaze"][[1, 2, 5]]).all()

    old_frames = [{key: value for key, value in item.items() if key != "fixation"}
                  for item in frames]
    legacy, _ = annotations(tmp_path, old_frames)
    for key in result:
        if key != "fixation":
            np.testing.assert_equal(result[key], legacy[key])
    assert (legacy["fixation"] == -1).all()


@pytest.mark.parametrize("value", [2, -1, "1", 0.5])
def test_preparation_rejects_invalid_fixation(tmp_path, value):
    with pytest.raises(ValueError, match="invalid fixation.*frame 100"):
        annotations(tmp_path, [frame(100, value)])


def test_preparation_rejects_conflicting_duplicate_labels(tmp_path):
    with pytest.raises(ValueError, match="conflicting fixation.*frame 100"):
        annotations(tmp_path, [frame(100, 0), frame(100, 1)])


@pytest.fixture
def indexed_cfg(tmp_path):
    frames = [frame(number, number % 2) for number in range(100, 112)]
    frames[1] = frame(101, 0, gaze=False)
    frames[2] = frame(102, None, gaze=False)
    index, _ = annotations(tmp_path, frames)
    np.savez(tmp_path / "train.npz", **index)
    cfg = get_cfg()
    cfg.MODEL.ARCH = "mvit"
    cfg.FIXATION.ENABLE = True
    cfg.TEST.NUM_ENSEMBLE_VIEWS = cfg.TEST.NUM_SPATIAL_CROPS = 1
    cfg.GAZELLE.INDEX_DIR = str(tmp_path)
    cfg.GAZELLE.FRAMES_DIR = str(tmp_path)
    cfg.DATA.NUM_FRAMES = 4
    cfg.DATA.SAMPLING_RATE = 1
    cfg.DATA.TRAIN_CROP_SIZE = cfg.DATA.TEST_CROP_SIZE = 16
    cfg.DATA.TRAIN_JITTER_SCALES = [16, 16]
    cfg.DATA.RANDOM_FLIP = False
    return cfg, index


@pytest.mark.parametrize("rate", [1, 2])
def test_loader_keeps_fixation_independent_of_gaze(indexed_cfg, monkeypatch, rate):
    cfg, index = indexed_cfg
    cfg.DATA.SAMPLING_RATE = rate
    dataset = Gazelle(cfg, "train")
    monkeypatch.setattr(np.random, "randint", lambda *args: 0)
    monkeypatch.setattr(dataset, "_read_frame", lambda *args: np.zeros((16, 16, 3), np.uint8))
    frames, labels, heatmaps, _, meta = dataset[0]
    assert frames[0].shape == (3, 4, 16, 16)
    assert heatmaps.shape == (4, 4, 4)
    if rate == 1:
        assert labels[:, 2].tolist() == [0, -1, -1, 0]
        assert meta["fixation"].tolist() == [0, 0, -1, 1]
        assert meta["index"].tolist() == [100, 101, 102, 103]
    else:
        assert labels[:, 2].tolist() == [0, -1, 0, 0]
        assert meta["fixation"].tolist() == [0, -1, 0, 1]
        assert meta["index"].tolist() == [100, 102, 104, 107]
    assert (dataset._fixation == index["fixation"]).all()


@pytest.mark.parametrize("failure", ["absent", "shape", "value", "unknown", "ineligible"])
def test_loader_validates_enabled_training_indexes(indexed_cfg, failure):
    cfg, index = indexed_cfg
    if failure == "absent":
        index.pop("fixation")
    elif failure == "shape":
        index["fixation"] = index["fixation"][:-1]
    elif failure == "value":
        index["fixation"][0] = 2
    elif failure == "unknown":
        index["fixation"][:] = -1
    else:
        cfg.DATA.NUM_FRAMES = 64
    np.savez(Path(cfg.GAZELLE.INDEX_DIR) / "train.npz", **index)
    with pytest.raises(ValueError, match="fixation"):
        Gazelle(cfg, "train")
    cfg.FIXATION.ENABLE = False
    Gazelle(cfg, "train")
    cfg.FIXATION.ENABLE = True
    Gazelle(cfg, "val", split_name="train")


def test_fixation_only_gaze_training_loads_indexed_targets_without_a_head(indexed_cfg, monkeypatch):
    cfg, index = indexed_cfg
    cfg.FIXATION.ENABLE = False
    cfg.GAZELLE.KL_FIXATION_ONLY = True
    monkeypatch.setattr(np.random, "randint", lambda *args: 0)
    monkeypatch.setattr(Gazelle, "_read_frame", lambda *args: np.zeros((16, 16, 3), np.uint8))
    _, labels, _, _, meta = Gazelle(cfg, "train")[0]
    assert labels[:, 2].tolist() == [0, -1, -1, 0]
    assert meta["fixation"].tolist() == [0, 0, -1, 1]
    assert "fixation" not in Gazelle(cfg, "val", split_name="train")[0][-1]
    index["fixation"][:] = 0
    np.savez(Path(cfg.GAZELLE.INDEX_DIR) / "train.npz", **index)
    with pytest.raises(ValueError, match="no observed gaze on fixation frames"):
        Gazelle(cfg, "train")


def test_masked_bce_ignores_unknown_and_handles_all_missing():
    logits = torch.tensor([[0.5, -0.5, float("nan")]], requires_grad=True)
    loss, count = masked_fixation_bce(logits, torch.tensor([[1, 0, -1]]), pos_weight=2)
    reference = torch.nn.functional.binary_cross_entropy_with_logits(
        logits[:, :2], torch.tensor([[1.0, 0.0]]), pos_weight=torch.tensor(2.0),
    )
    torch.testing.assert_close(loss, reference)
    assert count.item() == 2
    loss.backward()
    assert logits.grad[0, 2].item() == 0

    empty = torch.tensor([[float("nan")]], requires_grad=True)
    loss, count = masked_fixation_bce(empty, torch.tensor([[-1]]))
    assert loss.item() == 0 and count.item() == 0
    loss.backward()
    torch.testing.assert_close(empty.grad, torch.zeros_like(empty))


def test_distributed_masked_bce_matches_global_gradients(tmp_path):
    torch.set_num_threads(1)

    def worker(rank):
        torch.distributed.init_process_group(
            "gloo", init_method=f"file://{tmp_path}/rendezvous", rank=rank, world_size=2,
        )
        try:
            model = torch.nn.parallel.DistributedDataParallel(torch.nn.Linear(1, 1))
            for targets in (
                torch.tensor([[1, 0], [1, -1]]),
                torch.tensor([[1, 0], [-1, -1]]),
                torch.full((2, 2), -1),
            ):
                model.zero_grad()
                inputs = torch.tensor([[[1.0], [2.0]], [[3.0], [4.0]]])
                loss, count = masked_fixation_bce(
                    model(inputs[rank]).squeeze(-1).unsqueeze(0),
                    targets[rank].unsqueeze(0),
                )
                loss.backward()
                reference = torch.nn.Linear(1, 1)
                reference.load_state_dict(model.module.state_dict())
                prediction = reference(inputs).squeeze(-1)
                valid = targets >= 0
                expected = torch.nn.functional.binary_cross_entropy_with_logits(
                    prediction[valid], targets.float()[valid], reduction="sum",
                ) / valid.sum().clamp(min=1)
                expected.backward()
                assert count.item() == valid.sum().item()
                for actual, wanted in zip(model.parameters(), reference.parameters()):
                    torch.testing.assert_close(actual.grad, wanted.grad)
        finally:
            torch.distributed.destroy_process_group()

    torch.multiprocessing.start_processes(worker, nprocs=2, start_method="fork")


class PatchStub(torch.nn.Module):
    def forward(self, inputs):
        return inputs.mean(dim=(1, 3, 4))[:, ::2, None].expand(-1, -1, 96)


class BlockStub(torch.nn.Module):
    def forward(self, inputs, thw, return_glc=False):
        result = (inputs[..., :96], thw)
        return (*result, inputs) if return_glc else result


class UpsampleStub(torch.nn.Module):
    def forward(self, inputs, thw):
        return inputs.repeat_interleave(2, dim=1), [thw[0] * 2, *thw[1:]]


def small_glc(frames, enabled=True):
    """Exercise GLC's actual output branch without allocating its full backbone."""
    model = GLC_Gaze.__new__(GLC_Gaze)
    torch.nn.Module.__init__(model)
    cfg = get_cfg()
    cfg.DATA.NUM_FRAMES = frames
    cfg.DATA.TRAIN_CROP_SIZE = 4
    cfg.FIXATION.ENABLE = enabled
    model.cfg = cfg
    model.patch_stride = [2, 4, 4]
    model.patch_embed = PatchStub()
    model.cls_embed_on = model.global_embed_on = model.sep_pos_embed = False
    model.drop_rate = 0
    model.norm_stem = None
    model.pos_embed = torch.nn.Parameter(torch.zeros(1, frames // 2, 96))
    model.blocks = torch.nn.ModuleList([BlockStub() for _ in range(16)])
    model.stage_end = [0, 2, 13]
    model.global_fuse = BlockStub()
    model.norm = torch.nn.Identity()
    for number in range(1, 4):
        setattr(model, f"decode_block{number}", BlockStub())
    model.decode_block4 = UpsampleStub()
    model.classifier = torch.nn.Conv3d(96, 1, 1)
    if enabled:
        model.fixation_head = torch.nn.Linear(96, 1)
    return model


@pytest.mark.parametrize("frames", [8, 64])
def test_glc_output_contract_and_both_head_gradients(frames):
    model = small_glc(frames)
    inputs = [torch.randn(2, 3, frames, 4, 4)]
    heatmaps = model(inputs)
    assert heatmaps.shape == (2, 1, frames, 1, 1)
    outputs = model(inputs, return_fixation=True, return_glc=True)
    assert outputs["fixation_logits"].shape == (2, frames)
    torch.testing.assert_close(outputs["heatmaps"], heatmaps)
    legacy = model(inputs, return_glc=True)
    assert isinstance(legacy, list) and len(legacy) == 2
    torch.testing.assert_close(legacy[0], heatmaps)
    torch.testing.assert_close(legacy[1], outputs["glc"])
    (outputs["heatmaps"].square().mean() + outputs["fixation_logits"].square().mean()).backward()
    for parameter in (model.classifier.weight, model.fixation_head.weight, model.pos_embed):
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0

    disabled = small_glc(frames, enabled=False)
    disabled.load_state_dict(model.state_dict(), strict=False)
    torch.testing.assert_close(disabled(inputs), heatmaps)
    with pytest.raises(ValueError, match="FIXATION.ENABLE"):
        disabled(inputs, return_fixation=True)


def test_vjepa_uses_decoder_fixation_head_and_preserves_output_contract():
    """Exercise the V-JEPA output path without loading a pretrained encoder."""
    model = GLC_VJEPA.__new__(GLC_VJEPA)
    torch.nn.Module.__init__(model)
    model.cfg = get_cfg()
    model.cfg.FIXATION.ENABLE = True
    model.global_embed_num = 1
    model.freeze = True

    class Encoder(torch.nn.Module):
        def forward(self, inputs):
            features = inputs[:, 0, ::2, 0, 0, None].expand(-1, -1, 96)
            return [features] * 4

    class Pooler(torch.nn.Module):
        def forward(self, inputs):
            return inputs.mean(dim=1, keepdim=True)

    class Stage(torch.nn.Module):
        def forward(self, inputs, grid):
            return inputs, [32, 1, 1]

    class Decoder(torch.nn.Module):
        def forward(self, inputs, thw):
            return torch.cat([inputs[:, :1], inputs[:, 1:].repeat_interleave(2, dim=1)], 1), [64, 1, 1]

    class Pixels(torch.nn.Module):
        def forward(self, inputs):
            return inputs.new_zeros(1, 1, 1).expand(len(inputs), 32 * 64 * 64, 96)

    model.encoder = Encoder()
    model.pooler = Pooler()
    model.global_embed = torch.nn.Identity()
    model.global_proj = torch.nn.ModuleList([torch.nn.Identity() for _ in range(3)])
    model.pyramid = torch.nn.ModuleList([Stage() for _ in range(4)])
    model.global_fuse = BlockStub()
    model.norm = torch.nn.Identity()
    for number in range(1, 4):
        setattr(model, f"decode_block{number}", BlockStub())
    model.decode_block4 = Decoder()
    model.patch_embed = Pixels()
    model.classifier = torch.nn.Conv3d(96, 1, 1)
    model.fixation_head = torch.nn.Linear(96, 1)
    model.train()
    assert not model.encoder.training
    inputs = [torch.ones(1, 3, 64, 1, 1).expand(-1, -1, -1, 256, 256)]
    heatmaps = model(inputs)
    outputs = model(inputs, return_fixation=True, return_glc=True)
    torch.testing.assert_close(outputs["heatmaps"], heatmaps)
    assert outputs["fixation_logits"].shape == (1, 64)
    torch.testing.assert_close(model(inputs, return_glc=True)[1], outputs["glc"])
    (outputs["heatmaps"].sum() + outputs["fixation_logits"].sum()).backward()
    assert model.classifier.weight.grad.abs().sum() > 0
    assert model.fixation_head.weight.grad.abs().sum() > 0
    model.cfg.FIXATION.ENABLE = False
    with pytest.raises(ValueError, match="FIXATION.ENABLE"):
        model(inputs, return_fixation=True)


def test_lora_keeps_new_head_trainable_and_rejects_frozen_override():
    model = small_glc(8)
    apply_lora(model, model.cfg)
    assert all(parameter.requires_grad for parameter in model.fixation_head.parameters())
    model.cfg.LORA.TRAINABLE = ["classifier"]
    with pytest.raises(ValueError, match="fixation_head in LORA.TRAINABLE"):
        apply_lora(model, model.cfg)
    model.cfg.TRAIN.ENABLE = False
    apply_lora(model, model.cfg)
    assert model([torch.zeros(1, 3, 8, 4, 4)]).shape == (1, 1, 8, 1, 1)


def test_old_checkpoint_warmstart_and_dual_head_resume(tmp_path):
    baseline = small_glc(8, enabled=False)
    cfg = baseline.cfg
    cfg.NUM_GPUS = 0
    old_optimizer = torch.optim.SGD(baseline.parameters(), lr=0.1, momentum=0.9)
    path = cu.save_checkpoint(str(tmp_path / "old"), baseline, old_optimizer, 0, cfg)
    model = small_glc(8)
    head_before = model.fixation_head.weight.detach().clone()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    assert cu.load_checkpoint(path, model, data_parallel=False, optimizer=optimizer,
                              epoch_reset=True) == -1
    torch.testing.assert_close(model.classifier.weight, baseline.classifier.weight)
    torch.testing.assert_close(model.fixation_head.weight, head_before)
    assert not optimizer.state

    outputs = model([torch.randn(1, 3, 8, 4, 4)], return_fixation=True)
    (outputs["heatmaps"].square().mean() + outputs["fixation_logits"].square().mean()).backward()
    optimizer.step()
    path = cu.save_checkpoint(str(tmp_path / "dual"), model, optimizer, 1, model.cfg)
    restored = small_glc(8)
    restored_optimizer = torch.optim.SGD(restored.parameters(), lr=0.1, momentum=0.9)
    assert cu.load_checkpoint(
        path, restored, data_parallel=False, optimizer=restored_optimizer,
    ) == 1
    for key, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], value)
    assert len(restored_optimizer.state) == len(optimizer.state)


@pytest.mark.parametrize("key,value", [
    ("LOSS_WEIGHT", 0), ("LOSS_WEIGHT", float("nan")), ("POS_WEIGHT", -1),
    ("POS_WEIGHT", float("inf")),
])
def test_config_rejects_invalid_loss_settings(key, value):
    cfg = get_cfg()
    cfg.FIXATION.ENABLE = True
    cfg.MODEL.MODEL_NAME = "GLC_Gaze"
    cfg.TRAIN.DATASET = "gazelle"
    setattr(cfg.FIXATION, key, value)
    with pytest.raises(ValueError, match=f"FIXATION.{key}"):
        assert_and_infer_cfg(cfg)


@pytest.mark.parametrize("targets", [[1, 0], [-1, -1]])
@pytest.mark.parametrize("fixation_only", [False, True])
def test_training_combines_losses_with_optional_fixation_only_gaze_mask(
    monkeypatch, caplog, targets, fixation_only,
):
    from tools import train_gaze_net as training

    cfg = get_cfg()
    cfg.NUM_GPUS = 0
    cfg.FIXATION.ENABLE = True
    cfg.FIXATION.LOSS_WEIGHT = 2.0
    cfg.GAZELLE.KL_FIXATION_ONLY = fixation_only
    cfg.TRAIN.DATASET = "gazelle"
    cfg.TRAIN.MIXED_PRECISION = False
    cfg.MODEL.LOSS_FUNC = "kldiv"
    cfg.LOG_PERIOD = 1
    monkeypatch.setattr(training.metrics, "adaptive_f1", lambda *args, **kwargs: (0.5,) * 4)
    monkeypatch.setattr(training.metrics, "auc", lambda *args, **kwargs: 0.5)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.heatmaps = torch.nn.Parameter(torch.arange(8.0).reshape(1, 1, 2, 2, 2))
            self.fixation = torch.nn.Parameter(torch.zeros(1, 2))

        def forward(self, inputs, return_fixation=False):
            assert return_fixation
            return {"heatmaps": self.heatmaps, "fixation_logits": self.fixation}

    model = Model()
    before = model.heatmaps.detach().clone()
    logs = []
    writer = SimpleNamespace(add_scalars=lambda values, **kwargs: logs.append(values))
    noop = lambda *args, **kwargs: None
    meter = SimpleNamespace(**{key: noop for key in (
        "iter_tic", "data_toc", "update_stats", "iter_toc", "log_iter_stats",
        "log_epoch_stats", "reset",
    )})
    batch = ([torch.zeros(1, 3, 2, 4, 4)], torch.zeros(1, 2, 3),
             torch.full((1, 2, 2, 2), 0.25), None, {"fixation": torch.tensor([targets])})
    training.train_epoch(
        [batch], model, torch.optim.SGD(model.parameters(), lr=0.1),
        torch.amp.GradScaler("cuda", enabled=False), meter, 0, cfg, writer=writer,
    )
    scalars = {key: value for log in logs for key, value in log.items()}
    assert scalars["Train/loss"] == pytest.approx(
        scalars["Train/heatmap_loss"] + 2 * scalars["Train/fixation_loss"],
    )
    if targets == [1, 0]:
        assert scalars["Train/fixation_frames"] == 2
        assert model.fixation[0, 0] > 0 and model.fixation[0, 1] < 0
    else:
        assert scalars["Train/fixation_frames"] == 0
        assert scalars["Train/fixation_loss"] == 0
        torch.testing.assert_close(model.fixation, torch.zeros_like(model.fixation))
        assert "No fixation labels" in caplog.text
    if fixation_only:
        torch.testing.assert_close(before[:, :, 1], model.heatmaps[:, :, 1])
        assert torch.equal(before[:, :, 0], model.heatmaps[:, :, 0]) == (targets[0] != 1)
    else:
        assert not torch.equal(before[:, :, 1], model.heatmaps[:, :, 1])
