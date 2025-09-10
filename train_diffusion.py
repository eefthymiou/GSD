# Imports
from dataloader.shapenet import ShapeNet15kPointCloudsViTEmbs
from dataloader.transforms import DDPMNoisify, TorchSparseVoxelize
from torchsparse.utils.collate import sparse_collate_fn
from torch.utils.data import DataLoader
from models.ddpm_unet_cattn import SPVUnet
import torch
import torch.nn.functional as F

from pytorch_lightning.callbacks import ModelCheckpoint, Callback, LearningRateMonitor
from models.g_spvd import GSPVD
from utils.os_utils import save_code_to_conf
import json

import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, Callback, LearningRateMonitor
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning import Callback
from pytorch_lightning.loggers import WandbLogger
import wandb

import os

def train(args, specs):
    # creates a copy of current code / files in the config folder
    # save_code_to_conf(args.exp_dir) 
    
    # Extract arguments
    dataset_args = specs['dataset_args']
    model_args = specs['model_args']
    train_args = specs['train_args']
        
    # Create dataset
    train_dataset = ShapeNet15kPointCloudsViTEmbs(
        root_dir=dataset_args['path'],
        embed_dir=dataset_args['emb_path'],
        embed_type=dataset_args['embed_type'],
        split='train',
        categories=train_args['categories'],
        tr_sample_size=dataset_args['tr_sample_size'],
        random_subsample=train_args['random_subsample'],
        transforms=[DDPMNoisify(0.0001, 0.02, 1000), TorchSparseVoxelize()]
    )

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=sparse_collate_fn
    )

    val_dataset = ShapeNet15kPointCloudsViTEmbs(
        root_dir=dataset_args['path'],
        embed_dir=dataset_args['emb_path'],
        embed_type=dataset_args['embed_type'],
        split='val',
        categories=train_args['categories'],
        tr_sample_size=dataset_args['tr_sample_size'],
        random_subsample=train_args['random_subsample'],
        transforms=[DDPMNoisify(0.0001, 0.02, 1000), TorchSparseVoxelize()]
    )

    val_dataloader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=sparse_collate_fn
    )

    # Create model
    model = SPVUnet(
        voxel_size=model_args['voxel_size'],
        nfs=tuple(model_args['nfs']),
        cross_attn_chans=model_args['cross_attn_chans'],
        cross_attn_start=model_args['cross_attn_start'],
        cross_attn_cond_dim=model_args['cross_attn_cond_dim']
    )

    # Prepare for training
    training_steps = train_args['num_epochs'] * len(train_dataloader)
    model = GSPVD(
        model=model,
        lr=train_args['lr'],
        training_steps=training_steps
    )

    # pytorch lightning callbacks 
    callback = ModelCheckpoint(dirpath=args.exp_dir, filename='{epoch}', save_top_k=-1, save_last=False, every_n_epochs=train_args["log_freq"])
    lr_monitor = LearningRateMonitor(logging_interval='step')
    callbacks = [callback, lr_monitor]
    
    wandb_logger = WandbLogger(
        name=args.exp_dir,   
        project="GSD", 
        save_dir="wandb_logs",         
        log_model=False                 
    )
    
    # Create trainer
    trainer = pl.Trainer(
        max_epochs=train_args['num_epochs'],
        gradient_clip_val=train_args['gradient_clip_val'],
        log_every_n_steps=1,
        logger=wandb_logger,
        callbacks=callbacks,
        val_check_interval=1.0,
    )
    
    
    # Start training
    trainer.fit(model=model, train_dataloaders=train_dataloader, val_dataloaders=val_dataloader)

if __name__ == "__main__":
    import argparse
    
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument(
        "--exp_dir", "-e", required=True,
        help="This directory should include experiment specifications in 'specs.json,' and logging will be done in this directory as well.",
    )
    
    arg_parser.add_argument("--batch_size", "-b", type=int, default=32,
                          help="Override batch size from specs.json")
    arg_parser.add_argument("--workers", "-w", type=int, default=4,
                          help="Number of workers for data loading (default: 4)")
    
    args = arg_parser.parse_args()
    
    # Load specs
    specs_path = os.path.join(args.exp_dir, "specs.json")
    with open(specs_path, 'r') as f:
        specs = json.load(f)
    
    print("Loaded specs:", specs)
    
    # Pass both args and specs to train function
    train(args, specs)