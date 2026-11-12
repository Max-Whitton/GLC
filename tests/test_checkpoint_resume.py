import torch

from slowfast.config.defaults import get_cfg
from slowfast.utils import checkpoint as cu

import pytest
from tools import train_gaze_net as training


@pytest.mark.parametrize("previous_exists", [False, True])
def test_interrupted_save_does_not_publish_a_checkpoint(tmp_path, monkeypatch, previous_exists):
    cfg = get_cfg()
    cfg.NUM_GPUS = 0
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    if previous_exists:
        cu.save_checkpoint(str(tmp_path), model, optimizer, 0, cfg)

    def interrupted(checkpoint, stream):
        stream.write(b"partial")
        raise RuntimeError("interrupted")

    monkeypatch.setattr(cu.torch, "save", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        cu.save_checkpoint(str(tmp_path), model, optimizer, 1, cfg)
    assert cu.has_checkpoint(str(tmp_path)) is previous_exists
    if previous_exists:
        path = cu.get_last_checkpoint(str(tmp_path))
        assert path.endswith("checkpoint_epoch_00001.pyth")
        assert torch.load(path, weights_only=True)["epoch"] == 0


@pytest.mark.parametrize("validation_fails", [False, True])
def test_checkpoint_follows_all_validation_splits(tmp_path, monkeypatch, validation_fails):
    cfg = get_cfg()
    cfg.NUM_GPUS = 0
    cfg.TRAIN.MIXED_PRECISION = False
    cfg.TRAIN.DATASET = "gazelle"
    cfg.LOG_MODEL_INFO = False
    cfg.SOLVER.MAX_EPOCH = 1
    cfg.TENSORBOARD.ENABLE = False
    cfg.OUTPUT_DIR = str(tmp_path)
    events = []
    noop = lambda *args, **kwargs: None
    monkeypatch.setattr(training.logging, "setup_logging", noop)
    monkeypatch.setattr(training, "build_model", lambda cfg: torch.nn.Linear(1, 1))
    monkeypatch.setattr(training.optim, "construct_optimizer", noop)
    monkeypatch.setattr(training.cu, "load_train_checkpoint", lambda *args: 0)
    monkeypatch.setattr(training.loader, "construct_loader", lambda *args: [0])
    monkeypatch.setattr(training.loader, "shuffle_dataset", noop)
    monkeypatch.setattr(training, "TrainGazeMeter", noop)
    monkeypatch.setattr(training, "build_val", lambda cfg: {
        split: (split, None) for split in ("val_chunk", "val_kid", "val_exp")
    })
    monkeypatch.setattr(training, "train_epoch", lambda **kwargs: events.append("train"))
    monkeypatch.setattr(training.misc, "is_eval_epoch", lambda *args: True)
    monkeypatch.setattr(training.cu, "is_checkpoint_epoch", lambda *args: True)
    monkeypatch.setattr(training.misc, "aggregate_sub_bn_stats", noop)
    monkeypatch.setattr(training.cu, "save_checkpoint", lambda **kwargs: events.append("checkpoint"))

    def evaluate(loader, *args):
        events.append(loader)
        if validation_fails and loader == "val_kid":
            raise RuntimeError("validation interrupted")

    monkeypatch.setattr(training, "eval_epoch", evaluate)
    if validation_fails:
        with pytest.raises(RuntimeError, match="validation interrupted"):
            training._train(cfg)
        assert "checkpoint" not in events
    else:
        training._train(cfg)
        assert events == ["train", "val_chunk", "val_kid", "val_exp", "checkpoint"]
