import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytorch_lightning as pl
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning.callbacks import ModelSummary, EarlyStopping, ModelCheckpoint
import yaml

from data.flac_datamodule import FlacDataModule
from models.exp_e2e_jnf_snn import JNFSSFSNNExp

EXP_NAME = "JNF-SSF-SNN-E2E"


def setup_logging(tb_log_dir: str, version_id: int | None = None):
    if version_id is None:
        tb_logger = pl_loggers.TensorBoardLogger(tb_log_dir, name=EXP_NAME, log_graph=False)
        version_id = int((tb_logger.log_dir).split("_")[-1])
    else:
        tb_logger = pl_loggers.TensorBoardLogger(tb_log_dir, name=EXP_NAME, log_graph=False, version=version_id)
    return tb_logger, version_id


def get_trainer(devices, logger, max_epochs, gradient_clip_val, gradient_clip_algorithm, strategy, accelerator,
                early_stopping_callback, best_checkpoint_callback, epoch_checkpoint_callback):
    return pl.Trainer(
        enable_model_summary=True,
        logger=logger,
        devices=devices,
        log_every_n_steps=100,
        max_epochs=max_epochs,
        gradient_clip_val=gradient_clip_val,
        gradient_clip_algorithm=gradient_clip_algorithm,
        strategy=strategy,
        accelerator=accelerator,
        callbacks=[
            early_stopping_callback,
            best_checkpoint_callback,
            epoch_checkpoint_callback,
            ModelSummary(max_depth=2),
        ],
    )


if __name__ == "__main__":
    config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config", "e2e_jnf_snn_flac.yaml")
    with open(config_path, "r") as config_file:
        config = yaml.safe_load(config_file)

    pl.seed_everything(config.get("seed", 0), workers=True)

    tb_logger, _ = setup_logging(config["logging"]["tb_log_dir"])

    data_config = config["data"]
    stft_length = config["stft"]["stft_length_samples"]
    stft_shift = config["stft"]["stft_shift_samples"]

    dm = FlacDataModule(**data_config)

    exp = JNFSSFSNNExp(
        jnf_config=config["jnf"],
        snn_config=config["snn"],
        stft_length=stft_length,
        stft_shift=stft_shift,
        **config["experiment"],
    )

    early_stopping = EarlyStopping(
        monitor="val/loss",
        patience=10,
        mode="min",
        verbose=True,
    )

    best_checkpoint_callback = ModelCheckpoint(
        monitor="val/loss",
        save_top_k=1,
        mode="min",
        dirpath=config["logging"]["ckpt_dir"],
        filename="best",
    )
    epoch_checkpoint_callback = ModelCheckpoint(
        save_top_k=-1,
        dirpath=config["logging"]["ckpt_dir"],
        filename="e2e-{epoch:02d}",
    )

    trainer = get_trainer(
        logger=tb_logger,
        early_stopping_callback=early_stopping,
        best_checkpoint_callback=best_checkpoint_callback,
        epoch_checkpoint_callback=epoch_checkpoint_callback,
        **config["training"],
    )

    trainer.fit(exp, dm)
    trainer.test(exp, dm)
