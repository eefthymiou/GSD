#!/usr/bin/env python3

import torch
import torch.utils.data 
from torch.nn import functional as F
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, Callback, LearningRateMonitor
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning import Callback
import os
import json, csv
import time
from tqdm.auto import tqdm
from einops import rearrange, reduce
import numpy as np
import warnings

# add paths in model/__init__.py for new models
# from models import *
from models.combined_model_vae import CombinedModel
# from models.combined_model import CombinedModel
# from models.combined_model_ft import CombinedModel
# from models.pl_gs_model import CombinedModel

from diff_utils.helpers import * 
from dataloader.modulation_loader import MyModulationLoader
from dataloader.gaussian_loader import MyGaussianLoader


# weights and biases
from pytorch_lightning.loggers import WandbLogger
import wandb

def train(): 
    # initialize dataset and loader
    if specs['training_task'] == 'diffusion':
        train_dataset = MyModulationLoader(specs["train_data_path"], specs["latent_data_path"])
        test_dataset = MyModulationLoader(specs["train_data_path"], specs["latent_data_path"])
    else:
        train_dataset = MyGaussianLoader(specs["train_data_path"])
        test_dataset = MyGaussianLoader(specs["val_data_path"])
        # tiny_subset = torch.utils.data.Subset(train_dataset, indices=list(range(4)))
        
    train_dataloader = torch.utils.data.DataLoader(
            train_dataset,
            # tiny_subset,
            batch_size=args.batch_size,
            num_workers=args.workers,
            drop_last=True, 
            shuffle=True, 
            pin_memory=True,
            persistent_workers=True
        )

    test_dataloader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=args.batch_size, 
        num_workers=args.workers,
        drop_last=True,  
        shuffle=False,  
        pin_memory=True,
        persistent_workers=True
    )


    # creates a copy of current code / files in the config folder
    save_code_to_conf(args.exp_dir) 
    
    # pytorch lightning callbacks 
    callback = ModelCheckpoint(dirpath=args.exp_dir, filename='{epoch}', save_top_k=-1, save_last=False, every_n_epochs=specs["log_freq"])
    lr_monitor = LearningRateMonitor(logging_interval='step')
    
    callbacks = [callback, lr_monitor]

    # access to trainer
    steps_per_epoch = len(train_dataloader)
    print("steps_per_epoch : ", steps_per_epoch)

    model = CombinedModel(specs, steps_per_epoch)
    # note on loading from checkpoint:
    # if resuming from training modulation, diffusion, or end-to-end, just load saved checkpoint 
    # however, if fine-tuning end-to-end after training modulation and diffusion separately, will need to load sdf and diffusion checkpoints separately
    if args.resume == 'finetune':
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = model.load_from_checkpoint(specs["modulation_ckpt_path"], specs=specs, strict=False)
            # loads the diffusion model; directly calling diffusion_model.load_state_dict to prevent overwriting sdf and vae params
            ckpt = torch.load(specs["diffusion_ckpt_path"])
            new_state_dict = {}
            for k,v in ckpt['state_dict'].items():
                new_key = k.replace("diffusion_model.", "") # remove "diffusion_model." from keys since directly loading into diffusion model
                new_state_dict[new_key] = v
            model.diffusion_model.load_state_dict(new_state_dict)
        resume = None
    elif args.resume is not None:
        ckpt = "{}.ckpt".format(args.resume) if args.resume=='last' else "epoch={}.ckpt".format(args.resume)
        resume = os.path.join(args.exp_dir, ckpt)
    else:
        resume = None  

    wandb_logger = WandbLogger(
        name=args.exp_dir,             # optional: name of the run
        project="DiffGS", 
        save_dir="wandb_logs",         # where logs go locally
        log_model=False,
        config=specs
    )
    # logger=wandb_logger

    print("start training")
    trainer = pl.Trainer(
        accelerator='gpu',
        devices=-1,
        precision=32,
        max_epochs=specs["num_epochs"],
        gradient_clip_val=1.0,
        # max_epochs=1,
        callbacks=callbacks,
        log_every_n_steps=50,
        # default_root_dir=os.path.join("tensorboard_logs",args.exp_dir),
        logger=wandb_logger,
        val_check_interval=1.0,  # Validate after every epoch
    )
    
    trainer.fit(model=model, train_dataloaders=train_dataloader, val_dataloaders=test_dataloader, ckpt_path=resume)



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
    arg_parser.add_argument("--wan", default=0)

    args = arg_parser.parse_args()
    specs = json.load(open(os.path.join(args.exp_dir, "specs.json")))
    print(specs)

    train()
