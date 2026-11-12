import torch

from slowfast.config.defaults import get_cfg
from slowfast.visualization import wandb_vis as wb

import pytest
import sys
from types import SimpleNamespace


@pytest.fixture
def fake_sdk(monkeypatch, tmp_path):
    calls, definitions, logs, exits = [], [], [], []

    class Run:
        id = "generated"

        def __enter__(self):
            return self

        def __exit__(self, exception, value, traceback):
            exits.append(exception)

        def define_metric(self, name, **kwargs):
            definitions.append((name, kwargs))

        def log(self, values):
            logs.append(values)

    run = Run()

    def initialize(**kwargs):
        calls.append(kwargs)
        run.id = kwargs["id"]
        return run

    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(
        init=initialize, Settings=lambda **kwargs: kwargs,
    ))
    monkeypatch.setattr(wb.uuid, "uuid4", lambda: SimpleNamespace(hex="generated"))
    cfg = get_cfg()
    cfg.WANDB.ENABLE = True
    cfg.TRAIN.DATASET = "gazelle"
    cfg.OUTPUT_DIR = str(tmp_path)
    return cfg, run, calls, definitions, logs, exits


def test_split_axes_resume_and_error_cleanup(fake_sdk):
    cfg, _, calls, definitions, logs, exits = fake_sdk
    with wb.training_run(cfg) as run:
        wb.log_metrics(run, "train", {"loss": 0.4, "lr": 1e-4}, epoch=1, step=12)
        for split in cfg.GAZELLE.VAL_SPLITS:
            wb.log_metrics(run, split, {"f1": 0.6, "angular": None,
                                       "angular_frames": 0}, epoch=1)
    assert calls[0]["project"] == "glc"
    assert calls[0]["entity"] is None
    assert calls[0]["save_code"] is False
    assert calls[0]["settings"]["console"] == "off"
    assert calls[0]["settings"]["disable_code"] is True
    assert cfg.OUTPUT_DIR not in str(calls[0]["config"])
    assert ("train/*", {"step_metric": "train/step"}) in definitions
    for split in cfg.GAZELLE.VAL_SPLITS:
        assert (f"{split}/*", {"step_metric": f"{split}/epoch"}) in definitions
    assert logs[0] == {"train/loss": 0.4, "train/lr": 1e-4,
                       "train/step": 12, "train/epoch": 1}
    assert len(logs) == 4
    assert "val_chunk/angular" not in logs[1]
    with pytest.raises(RuntimeError, match="training failed"):
        with wb.training_run(cfg, resume=True):
            raise RuntimeError("training failed")
    assert calls[1]["id"] == calls[0]["id"]
    assert calls[1]["resume"] == "allow"
    assert exits == [None, RuntimeError]


def test_nonroot_and_disabled_reporting_never_initializes(fake_sdk, monkeypatch):
    cfg, run, calls, _, logs, _ = fake_sdk
    monkeypatch.setattr(wb.du, "is_root_proc", lambda: False)
    with wb.training_run(cfg) as inactive:
        assert inactive is None
    wb.log_metrics(run, "train", {"loss": 1}, 1)
    assert not calls and not logs
    monkeypatch.setattr(wb.du, "is_root_proc", lambda: True)
    cfg.WANDB.ENABLE = False
    with wb.training_run(cfg) as inactive:
        assert inactive is None
    assert not calls


def test_real_offline_sdk_records_metrics_without_network(tmp_path):
    pytest.importorskip("wandb")
    cfg = get_cfg()
    cfg.WANDB.ENABLE = True
    cfg.WANDB.MODE = "offline"
    cfg.TRAIN.DATASET = "gazelle"
    cfg.OUTPUT_DIR = str(tmp_path)
    with wb.training_run(cfg) as run:
        wb.log_metrics(run, "train", {"loss": 0.2}, epoch=1, step=0)
        for split in cfg.GAZELLE.VAL_SPLITS:
            wb.log_metrics(run, split, {"f1": 0.7, "roc_auc": 0.8}, epoch=1)
        assert run.summary["train/loss"] == pytest.approx(0.2)
        assert run.summary["val_exp/roc_auc"] == pytest.approx(0.8)
    assert (tmp_path / "wandb_run_id.txt").is_file()
    assert list((tmp_path / "wandb").glob("offline-run-*/*.wandb"))


def test_training_batch_reports_without_tensorboard(fake_sdk, monkeypatch):
    from tools import train_gaze_net as training

    cfg, run, _, _, logs, _ = fake_sdk
    cfg.NUM_GPUS = 0
    cfg.TRAIN.MIXED_PRECISION = False
    cfg.MODEL.LOSS_FUNC = "kldiv"
    monkeypatch.setattr(training.metrics, "adaptive_f1", lambda *args, **kwargs: (0.5, 0.6, 0.4, 0.01))
    monkeypatch.setattr(training.metrics, "auc", lambda *args, **kwargs: 0.8)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = torch.nn.Parameter(torch.arange(32, dtype=torch.float32).reshape(1, 1, 2, 4, 4))

        def forward(self, inputs):
            return self.logits

    model = Model()
    before = model.logits.detach().clone()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    noop = lambda *args, **kwargs: None
    meter = SimpleNamespace(**{name: noop for name in (
        "iter_tic", "data_toc", "update_stats", "iter_toc",
        "log_iter_stats", "log_epoch_stats", "reset",
    )})
    loader = [([torch.zeros(1, 3, 2, 4, 4)], torch.zeros(1, 2, 3),
               torch.full((1, 2, 4, 4), 1 / 16), None, {})]
    training.train_epoch(loader, model, optimizer, torch.amp.GradScaler("cuda", enabled=False),
                         meter, 2, cfg, wandb_run=run)
    assert logs[0]["train/epoch"] == 3
    assert logs[0]["train/step"] == 2
    assert logs[0]["train/f1"] == 0.5
    assert logs[0]["train/auc"] == 0.8
    assert {"train/loss", "train/lr", "train/precision", "train/recall", "train/threshold"} <= logs[0].keys()
    assert not torch.equal(before, model.logits)
