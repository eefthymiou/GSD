import os
import json
import time
import warnings

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.nn import functional as F

import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning import loggers as pl_loggers

# weights & biases (optional via --wan 1)
from pytorch_lightning.loggers import WandbLogger
import wandb  # safe even if not used

from tqdm.auto import tqdm
from einops import rearrange, reduce

# your code
# from models.combined_model import CombinedModel
from models.combined_model_vae import CombinedModel
from diff_utils.helpers import *  # uses save_code_to_conf
# from dataloader.modulation_loader import MyModulationLoader
from dataloader.gaussian_loader import MyGaussianLoader
from dataloader.embedding_loader import EmbeddingLoader  


def train():
    # initialize dataset and loader
    if specs.get('training_task') == 'diffusion':
        emb_root = specs['embeddings_data_path']
        train_dataset = EmbeddingLoader(emb_root, split="train")
        val_dataset = EmbeddingLoader(emb_root, split="val")
    else:
        train_dataset = MyGaussianLoader(specs["train_data_path"])
        val_dataset = MyGaussianLoader(specs["val_data_path"])

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=args.workers,
        drop_last=True,
        shuffle=True,
        pin_memory=True,
        persistent_workers=(args.workers > 0),
    )

    val_dataloader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        num_workers=args.workers,
        drop_last=False,        # keep full val set
        shuffle=False,
        pin_memory=True,
        persistent_workers=(args.workers > 0),
    )

    # creates a copy of current code / files in the config folder
    save_code_to_conf(args.exp_dir)

    # --- callbacks ---
    # periodic snapshots every log_freq epochs (same dir)
    periodic_ckpt = ModelCheckpoint(
        dirpath=args.exp_dir,
        filename="{epoch:03d}",
        save_top_k=-1,                          # keep all periodic epochs
        save_last=False,                        # don't write last.ckpt
        every_n_epochs=specs.get("log_freq", 100),
        save_weights_only=True,                 # faster, smaller files
    )
    
    # best-by-validation metric; saves ONLY when it improves
    best_ckpt = ModelCheckpoint(
        dirpath=args.exp_dir,
        filename="best-{epoch:03d}",
        monitor="val-diff_1000_loss",                     # or your chosen key
        mode="min",
        save_top_k=1,                           # keep only the single best
        save_last=False,                        # no last.ckpt
        save_weights_only=True,                 # faster, smaller files
        save_on_train_epoch_end=False,          # save at val end only
    )
    lr_monitor = LearningRateMonitor(logging_interval='step')
    callbacks = [periodic_ckpt, best_ckpt, lr_monitor]

    # access to trainer
    steps_per_epoch = len(train_dataloader)
    print("steps_per_epoch :", steps_per_epoch)

    model = CombinedModel(specs, steps_per_epoch)

    # finetune driven by specs
    finetune_ckpt = specs.get("finetune", None)
    if finetune_ckpt:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = CombinedModel.load_from_checkpoint(
                finetune_ckpt,
                specs=specs,
                steps_per_epoch=steps_per_epoch,
                strict=False,
            )

    # logging
    if int(args.wan) == 1:
        logger = WandbLogger(
            name=args.exp_dir,
            project="DiffGS",
            save_dir="wandb_logs",
            log_model=False,
            config=specs,
        )
    else:
        logger = pl_loggers.CSVLogger(save_dir=os.path.join(args.exp_dir, "logs"))

    print("start training")
    trainer = pl.Trainer(
        accelerator="auto",
        devices="auto",
        precision=32,
        max_epochs=specs["num_epochs"],
        gradient_clip_val=1.0,
        callbacks=callbacks,
        log_every_n_steps=50,
        logger=logger,
        val_check_interval=1.0,   # Validate after every epoch
    )

    trainer.fit(
        model=model,
        train_dataloaders=train_dataloader,
        val_dataloaders=val_dataloader
    )


if __name__ == "__main__":
    import argparse

    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument(
        "--exp_dir", "-e", required=True,
        help="This directory should include experiment specifications in 'specs.json,' and logging will be done in this directory as well.",
    )
    arg_parser.add_argument(
        "--resume", "-r", default=None,
        help="continue from previous saved logs, integer value, 'last', or 'finetune'",
    )
    arg_parser.add_argument("--batch_size", "-b", default=4, type=int)
    arg_parser.add_argument("--workers", "-w", default=4, type=int)
    arg_parser.add_argument("--point2gs", action="store_true", default=False)
    arg_parser.add_argument("--wan", default=1, help="use Weights & Biases logging if set to 1")

    args = arg_parser.parse_args()
    specs = json.load(open(os.path.join(args.exp_dir, "specs.json")))
    print(specs)

    train()