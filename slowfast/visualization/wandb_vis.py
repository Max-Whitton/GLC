"""Root-only, split-grouped W&B metrics without code or checkpoint uploads."""

from fvcore.common.config import CfgNode

import slowfast.utils.distributed as du

import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Iterator, Optional, Union

if TYPE_CHECKING:
    from wandb.sdk.wandb_run import Run


Scalar = Union[float, int, str, None]


@contextmanager
def training_run(cfg: CfgNode, resume: bool = False) -> Iterator[Optional["Run"]]:
    if not cfg.WANDB.ENABLE or not du.is_root_proc():
        yield None
        return
    if cfg.WANDB.MODE not in ("online", "offline"):
        raise ValueError("WANDB.MODE must be online or offline; use WANDB.ENABLE to disable reporting")
    import wandb

    directory = Path(cfg.OUTPUT_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    id_file = directory / "wandb_run_id.txt"
    reuse = resume and id_file.is_file()
    run_id = id_file.read_text().strip() if reuse else uuid.uuid4().hex
    if not run_id:
        raise ValueError(f"Empty W&B run ID in {id_file}")
    # Deliberately whitelist hyperparameters instead of uploading paths or the
    # entire config, which may contain private experiment metadata.
    config = {
        "model": cfg.MODEL.MODEL_NAME, "dataset": cfg.TRAIN.DATASET,
        "loss": cfg.MODEL.LOSS_FUNC, "num_frames": cfg.DATA.NUM_FRAMES,
        "sampling_rate": cfg.DATA.SAMPLING_RATE, "batch_size": cfg.TRAIN.BATCH_SIZE,
        "optimizer": cfg.SOLVER.OPTIMIZING_METHOD, "learning_rate": cfg.SOLVER.BASE_LR,
        "weight_decay": cfg.SOLVER.WEIGHT_DECAY, "epochs": cfg.SOLVER.MAX_EPOCH,
        "warmup_epochs": cfg.SOLVER.WARMUP_EPOCHS, "seed": cfg.RNG_SEED,
        "mixed_precision": cfg.TRAIN.MIXED_PRECISION,
        "precision_dtype": cfg.TRAIN.MIXED_PRECISION_DTYPE,
        "initialization": "pretrained" if cfg.TRAIN.CHECKPOINT_FILE_PATH else "scratch",
        "warmup_start_lr": cfg.SOLVER.WARMUP_START_LR,
        "cosine_end_lr": cfg.SOLVER.COSINE_END_LR,
    }
    with wandb.init(
        project=cfg.WANDB.PROJECT, entity=cfg.WANDB.ENTITY or None,
        name=cfg.WANDB.NAME or None, mode=cfg.WANDB.MODE, dir=str(directory),
        group=cfg.WANDB.GROUP or None,
        id=run_id, resume=("allow" if reuse else "never") if cfg.WANDB.MODE == "online" else None,
        config=config, save_code=False,
        settings=wandb.Settings(disable_git=True, disable_code=True, console="off",
                                x_disable_meta=True, x_disable_stats=True),
    ) as run:
        id_file.write_text(run.id + "\n")
        run.define_metric("train/step")
        run.define_metric("train/*", step_metric="train/step")
        splits = cfg.GAZELLE.VAL_SPLITS if cfg.TRAIN.DATASET == "gazelle" else ["val"]
        for split in splits:
            run.define_metric(f"{split}/epoch")
            run.define_metric(f"{split}/*", step_metric=f"{split}/epoch")
        yield run


def log_metrics(
    run: Optional["Run"],
    split: str,
    metrics: Dict[str, Scalar],
    epoch: int,
    step: Optional[int] = None,
) -> None:
    if run is None or not du.is_root_proc():
        return
    values = {f"{split}/{key}": value for key, value in metrics.items() if value is not None}
    values[f"{split}/epoch"] = epoch
    if step is not None:
        values[f"{split}/step"] = step
    run.log(values)
