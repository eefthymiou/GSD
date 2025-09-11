#!/usr/bin/env python3

import torch
import torch.utils.data 
from torch.nn import functional as F
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, Callback, LearningRateMonitor
from pytorch_lightning import loggers as pl_loggers

import os
import json, csv
import time
from tqdm.auto import tqdm
from einops import rearrange, reduce
import numpy as np
import trimesh
import warnings

# from models.combined_model import CombinedModel
from models.combined_model_vae import CombinedModel
# from models.combined_model_ft import CombinedModel

from dataloader.gaussian_loader import MyGaussianLoader

from diff_utils.helpers import * 

def test_modulations():
    with torch.no_grad():
        
        test_dataset = MyGaussianLoader(specs["val_data_path"])
        test_dataloader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=4, 
            num_workers=4,
            drop_last=True, shuffle=False
        )
    
        try:
            ckpt = specs["modulation_ckpt_path"]
            model = CombinedModel.load_from_checkpoint(ckpt, specs=specs).cuda().eval()
            print(f"Model {ckpt} loaded")
        except:
            print("MODEL DID NOT LOADED")
            model = CombinedModel(specs).cuda().eval()
    
        # model = CombinedModel(specs).cuda().eval()
        
        # Set up trainer for testing only
        trainer = pl.Trainer(
            accelerator='gpu',
            devices=1,  # Use 1 GPU (more predictable memory usage)
            precision=32,
            enable_progress_bar=False,
            max_epochs=1,
            logger=False,  # Disable logging if you just want to print
            enable_checkpointing=False,  # No checkpoint saving during test
        )
        
        # Run the test
        trainer.test(model=model, dataloaders=test_dataloader)
                       

if __name__ == "__main__":

    import argparse

    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument(
        "--exp_dir", "-e", required=True,
        help="This directory should include experiment specifications in 'specs.json,' and logging will be done in this directory as well.",
    )

    arg_parser.add_argument("--num_samples", "-n", default=5, type=int, help='number of samples to generate and reconstruct')

    arg_parser.add_argument("--epoches", default=100, type=int, help='number of epoches to generate and reconstruct')

    arg_parser.add_argument("--filter", default=False, help='whether to filter when sampling conditionally')

    args = arg_parser.parse_args()
    specs = json.load(open(os.path.join(args.exp_dir, "specs.json")))
    print(specs["Description"])

    if specs['training_task'] == 'modulation':
        test_modulations()
    elif specs['training_task'] == 'combined':
        test_generation()

