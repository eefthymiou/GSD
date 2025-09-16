import torch
import torch.utils.data 
from torch.nn import functional as F
import pytorch_lightning as pl
from pytorch_lightning.utilities.model_summary import summarize
import time
# add paths in model/__init__.py for new models
from models import *

# for generation
# import sys
import os    
# sys.path.append("../utils")
from utils.convert import store, denorm_gs


def quaternion_angle_error(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """
    Computes the angular difference (in degrees) between two sets of quaternions.
    
    Args:
        q1 (torch.Tensor): shape (B, K, 4) or (B, 4)
        q2 (torch.Tensor): shape (B, K, 4) or (B, 4)

    Returns:
        torch.Tensor: Tensor of shape (B*K,) containing angular errors in degrees,
                      with NaNs removed (if q2 is zero).
    """
    if q1.ndim == 3:
        q1 = q1.reshape(-1, 4)
        q2 = q2.reshape(-1, 4)

    # Normalize
    q1 = q1 / q1.norm(dim=-1, keepdim=True)
    q2 = q2 / q2.norm(dim=-1, keepdim=True)

    eps = 1e-7
    dot_product = torch.sum(q1 * q2, dim=-1)  # (B, K)
    dot_product = torch.clamp(dot_product.abs(), -1.0 + eps, 1.0 - eps)

    theta = 2.0 * torch.acos(dot_product)
    return theta


def calc_rotation_loss(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    loss = quaternion_angle_error(q1,q2)
    return loss.mean()

class CombinedModel(pl.LightningModule):
    def __init__(self, specs, steps_per_epoch: int = -1, bs: int = 32):
        super().__init__()
        self.specs = specs
        self.steps_per_epoch = steps_per_epoch
        self.bs = bs

        self.task = specs['training_task']  # 'modulation' or 'diffusion'
        assert self.task in ('modulation', 'diffusion'), \
            "This module currently supports 'modulation' (VAE) or 'diffusion' tasks."

        # -------------------------
        # Accumulators for test
        # -------------------------
        self.test_scale_loss = 0.0
        self.test_rotation_loss = 0.0
        self.test_color_loss = 0.0
        self.test_recon_loss = 0.0
        self.test_num_batches = 0

        # -------------------------
        # Build submodules
        # -------------------------
        if self.task == 'modulation':
            # --- Frozen GS model (feature extractor & heads) ---
            self.gs_model = GsModel(specs=specs)
            gs_model_pth = os.path.join(self.specs.get("gs_model_pth_path"), "gs_model.pth")
            self.gs_model.load_state_dict(torch.load(gs_model_pth, weights_only=True))
            
            # freeze params
            for p in self.gs_model.parameters():
                p.requires_grad = False
            
            # lock BN/Dropout
            self.gs_model.eval()
            
            print(f"[CombinedModel] Loaded, froze, and set gs_model to eval: {gs_model_pth}")

            # VAE
            feature_dim = specs["GSModelSpecs"]["latent_dim"]
            modulation_dim = feature_dim * 3
            hidden_dims = [modulation_dim] * 5
            dropout = specs.get("dropout", 0.0)
            self.vae_model = BetaVAE(
                in_channels=feature_dim * 3,
                latent_dim=modulation_dim,
                hidden_dims=hidden_dims,
                kl_std=specs.get("latent_std", 1.0),
                dropout=dropout,
                free_nats=specs.get("free_nats", 0.1),
                use_charbonnier=specs.get("use_charbonnier", False),
            )

        if self.task == 'diffusion':
            self.diffusion_model = DiffusionModel(
                model=DiffusionNet(**specs["diffusion_model_specs"]),
                **specs["diffusion_specs"]
            )

    # -------------------------
    # KLD weight schedule
    # -------------------------
    def get_kld_weight(self, current_epoch):
        if current_epoch < self.specs.get("ae_warmstart_epochs", 0):
            return 0.0
        max_kld = self.specs.get('max_kld_weight', 5e-3)  
        midpoint = self.specs.get('kld_warmup_epochs', 50)
        steepness = self.specs.get('kld_steepness', 0.05)
        # logistic
        return float(max_kld / (1 + np.exp(-steepness * (current_epoch - midpoint))))

    # -------------------------
    # Optimizers / schedulers
    # -------------------------
    def configure_optimizers(self):
        # Using a safe total_steps even if steps_per_epoch hasn't been set properly yet.
        total_steps = self.trainer.max_epochs * max(1, self.steps_per_epoch)

        if self.task == 'modulation':
            # --- build parameter groups: no WD on norms/biases ---
            decay, no_decay = [], []
            for n, p in self.named_parameters():
                if not p.requires_grad:
                    continue
                is_norm = (p.ndim == 1) or n.endswith(".bias") or ("norm" in n.lower()) or ("bn" in n.lower())
                (no_decay if is_norm else decay).append(p)
        
            weight_decay = float(self.specs.get("weight_decay", 1e-4))  # smaller WD is typical for VAEs
            lr = float(self.specs.get('lr', 3e-4))                      # a bit higher for AE warm-start
        
            optimizer = torch.optim.AdamW(
                [
                    {"params": decay,    "weight_decay": weight_decay},
                    {"params": no_decay, "weight_decay": 0.0},
                ],
                lr=lr, betas=(0.9, 0.999), eps=1e-8
            )
        
            # compute total_steps safely
            steps_per_epoch = max(getattr(self, "steps_per_epoch", 0), 1)
            total_steps = int(self.trainer.max_epochs) * steps_per_epoch
        
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=lr,
                total_steps=total_steps,
                pct_start=0.36, 
                anneal_strategy="cos",
                div_factor=10.0,
                final_div_factor=25.0,
            )
        
            return [optimizer], [{
                "scheduler": scheduler,
                "interval": "step",
                "name": "lr_vae"
            }]
            
        elif self.task == 'diffusion': 
            # common lr from specs (set specs["diff_lr"] = 2e-6 for this run)
            base_lr = float(self.specs.get("diff_lr", 2e-6))
        
            # --- FINETUNE BRANCH: AdamW + Cosine to a small floor ---
            if self.specs.get("finetune", None):
                wd = float(self.specs.get("weight_decay", 1e-4))
                optimizer = torch.optim.AdamW(self.parameters(), lr=base_lr, weight_decay=wd)
        
                T_epochs = int(self.specs.get("num_epochs", 50))  # cosine over epochs
                eta_min = max(base_lr * 0.1, 2e-7)                # ~2e-7 floor
        
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=T_epochs, eta_min=eta_min
                )
                return {
                    "optimizer": optimizer,
                    "lr_scheduler": {
                        "scheduler": scheduler,
                        "interval": "epoch",
                        "name": "diff_lr",
                    },
                }
        
            # --- DEFAULT TRAIN BRANCH: Adam + OneCycleLR ---
            optimizer = torch.optim.Adam(self.parameters(), lr=base_lr)
            total_steps = self.steps_per_epoch * int(self.specs.get("num_epochs", 50))
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer, max_lr=base_lr, total_steps=total_steps
            )
            return [optimizer], [{
                "scheduler": scheduler,
                "interval": "step",
                "name": "diff_lr",
            }]

    # -------------------------
    # Checkpoint hooks
    # -------------------------
    def on_train_end(self):
        if self.task == 'modulation':
            save_path = os.path.join(self.specs['save_path'], 'vae_model.pth')
            torch.save(self.vae_model.state_dict(), save_path)
            print(f"[CombinedModel] Saved VAE to {save_path}")

    def on_train_epoch_end(self):
        if self.task == 'modulation':
            if (self.current_epoch + 1) % int(self.specs.get("save_every_epochs", 100)) == 0:
                save_path = os.path.join(self.specs['save_path'], f'vae_model_epoch_{self.current_epoch}.pth')
                torch.save(self.vae_model.state_dict(), save_path)
                print(f"[CombinedModel] Saved VAE checkpoint to {save_path}")

    def on_validation_epoch_end(self):
         if self.task == 'diffusion':
            with torch.no_grad():
                z = self.diffusion_model.generate_unconditional(num_samples=16)
            self.log("sample_mean", z.mean(), prog_bar=False)
            self.log("sample_std",  z.std(),  prog_bar=False)

    def on_test_epoch_end(self):
        # Averages
        denom = max(1, self.test_num_batches)
        avg_scale_loss = self.test_scale_loss / denom
        avg_rotation_loss = self.test_rotation_loss / denom
        avg_color_loss = self.test_color_loss / denom
        avg_recon_loss = self.test_recon_loss / denom

        # Log
        self.log('avg_scale_loss', avg_scale_loss)
        self.log('avg_rotation_loss', avg_rotation_loss)
        self.log('avg_color_loss', avg_color_loss)
        self.log('avg_recon_loss', avg_recon_loss)

        # Reset accumulators
        self.test_scale_loss = 0.0
        self.test_rotation_loss = 0.0
        self.test_color_loss = 0.0
        self.test_recon_loss = 0.0
        self.test_num_batches = 0

    # -------------------------
    # Training / validation
    # -------------------------
    def training_step(self, batch, batch_idx):
        if self.task == 'modulation':
            return self._shared_modulation_step(batch, batch_idx, stage="train")
        elif self.task == 'diffusion':
            return self._train_diffusion(batch)

    def validation_step(self, batch, batch_idx):
        if self.task == 'modulation':
            return self._shared_modulation_step(batch, batch_idx, stage="val")
        elif self.task == 'diffusion':
            return self._val_diffusion(batch)

    def test_step(self, batch, batch_idx):
        if self.task == 'modulation':
            return self._test_modulation(batch, batch_idx)

    # -------------------------
    # Modulation (VAE) steps
    # -------------------------
    def _shared_modulation_step(self, x, batch_idx, stage: str = "train"):
        gs = x['gs']                                 # (B, N, 14)
        B = gs.shape[0]
        gaussian_xyz = gs[:, :, :3]

        # Plane features: three (256,64,64) -> concat (768,64,64)
        with torch.no_grad():
            plane_features = self.gs_model.pointnet.get_plane_features(gs)  # tuple of 3x (B,256,64,64)
        original_features = torch.cat(plane_features, dim=1)               # (B,768,64,64)

        # VAE forward
        recons, data, mu, logvar, z = self.vae_model(original_features)
        kld_weight = self.get_kld_weight(self.current_epoch)
        total_vae_loss, recon_loss, kl_loss, kl_weighted = self.vae_model.loss_function(
            recons, data, mu, logvar, M_N=kld_weight
        )

        # Heads: color, scale, rotation from reconstructed planes
        pred_color, pred_scale, pred_rot = self.gs_model.forward_with_plane_features(recons, gaussian_xyz)
            
        # Scale L1
        pred_scale = pred_scale.squeeze()[:, :, 0:3]
        gt_scale = gs.squeeze()[:, :, 4:7]
        scale_loss = F.l1_loss(pred_scale, gt_scale, reduction='none')
        scale_loss = reduce(scale_loss, 'b ... -> b (...)', 'mean').mean()

        # Rotation: quaternion angular error (degrees)
        pred_rot = pred_rot.squeeze()[:, :, 0:4]
        gt_rot = gs.squeeze()[:, :, 7:11]
        rotation_loss = calc_rotation_loss(pred_rot, gt_rot)

        # Color L1
        pred_color = pred_color.squeeze()[:, :, 0:3]
        gt_color = gs.squeeze()[:, :, 11:14]
        color_loss = F.l1_loss(pred_color, gt_color, reduction='none')
        color_loss = reduce(color_loss, 'b ... -> b (...)', 'mean').mean()

        # -------------------------
        # Apply base weights first
        # -------------------------
        scale_loss = self.specs['scale_weight_loss'] * scale_loss
        rotation_loss = self.specs['rotation_weight_loss'] * rotation_loss
        color_loss = self.specs['color_weight_loss'] * color_loss
        
        # -------------------------
        # Final loss (base weights × constant λ)
        # -------------------------
        loss = (
            total_vae_loss
            + self.specs['λ_color'] * color_loss
            + self.specs['λ_scale'] * scale_loss
            + self.specs['λ_rotation'] * rotation_loss
        )

        # Pretty print once per epoch (first batch)
        if stage == "train" and (batch_idx % max(1, self.steps_per_epoch) == 0):
            print("\n[Train stats]")
            print(f"LR: {self.lr_schedulers().get_last_lr()[0]:.6f}")
            
            print(f"GT color: min {gt_color.min():.3f} max {gt_color.max():.3f} mean {gt_color.mean():.3f} std {gt_color.std():.3f}")
            print(f"Pred color: min {pred_color.min():.3f} max {pred_color.max():.3f} mean {pred_color.mean():.3f} std {pred_color.std():.3f}")
            print(f"COLOR LOSS: {color_loss:.6f}  λ·color: {(self.specs['λ_color'] * color_loss):.6f}")

            print(f"GT rot: min {gt_rot.min():.3f} max {gt_rot.max():.3f} mean {gt_rot.mean():.3f} std {gt_rot.std():.3f}")
            print(f"Pred rot: min {pred_rot.min():.3f} max {pred_rot.max():.3f} mean {pred_rot.mean():.3f} std {pred_rot.std():.3f}")
            print(f"ROT LOSS(rad): {rotation_loss:.6f}  λ·rot: {(self.specs['λ_rotation'] * rotation_loss):.6f}")

            print(f"GT scale: min {gt_scale.min():.3f} max {gt_scale.max():.3f} mean {gt_scale.mean():.3f}")
            print(f"Pred scale: min {pred_scale.min():.3f} max {pred_scale.max():.3f} mean {pred_scale.mean():.3f}")
            print(f"SCALE LOSS: {scale_loss:.6f}  λ·scale: {(self.specs['λ_scale'] * scale_loss):.6f}")

            print(f"LATENT: min {z.min():.3f} max {z.max():.3f} mean {z.mean():.3f} std {z.std():.3f}")
            print(f"MU: min {mu.min():.3f} max {mu.max():.3f} mean {mu.mean():.3f} std {mu.std():.3f}")
            print(f"FEATURES: min {original_features.min():.3f} max {original_features.max():.3f} "
                  f"mean {original_features.mean():.3f} std {original_features.std():.3f}")
            print(f"RECON: min {recons.min():.3f} max {recons.max():.3f} mean {recons.mean():.3f} std {recons.std():.3f}")

            print(f"VAE total: {total_vae_loss:.6f}  recon: {recon_loss:.6f}  β·KL: {kl_weighted:.6f}")
            print(f"TOTAL LOSS: {loss:.6f}\n")

        # Logging
        if stage == "train":
            self.log("loss", loss, batch_size=B)
            self.log("scale", scale_loss, batch_size=B)
            self.log("rotation", rotation_loss, batch_size=B)
            self.log("color", color_loss, batch_size=B)
            self.log("vae", total_vae_loss, batch_size=B)
            self.log("recon_loss", recon_loss, batch_size=B)
            self.log("kl_weighted", kl_weighted, batch_size=B)
            self.log('kld_weight', kld_weight, batch_size=B)
            self.log("mu_mean", mu.mean(), batch_size=B)
            self.log("mu_std", mu.std(), batch_size=B)
            self.log("z_mean", z.mean(), batch_size=B)
            self.log("z_std", z.std(), batch_size=B)
            self.log("logvar_mean", logvar.mean(), batch_size=B)
            self.log("latent_norm_mean", z.norm(dim=1).mean(), batch_size=B)
            self.log("latent_norm_std", z.norm(dim=1).std(), batch_size=B)

        elif stage == "val":
            self.log("val-loss", loss, batch_size=B)
            self.log("val-scale", scale_loss, batch_size=B)
            self.log("val-rotation", rotation_loss, batch_size=B)
            self.log("val-color", color_loss, batch_size=B)
            self.log("val-vae", total_vae_loss, batch_size=B)
            self.log("val-recon_loss", recon_loss, batch_size=B)
            self.log("val-kl_weighted", kl_weighted, batch_size=B)
            self.log("val-mu_mean", mu.mean(), batch_size=B)
            self.log("val-mu_std", mu.std(), batch_size=B)
            self.log("val-z_mean", z.mean(), batch_size=B)
            self.log("val-z_std", z.std(), batch_size=B)
            self.log("val-logvar_mean", logvar.mean(), batch_size=B)
            self.log("val-latent_norm_mean", z.norm(dim=1).mean(), batch_size=B)
            self.log("val-latent_norm_std", z.norm(dim=1).std(), batch_size=B)

        return loss

    def _test_modulation(self, x, batch_idx):
        gs = x['gs']                     # (B, N, 14)
        B = gs.shape[0]
        gaussian_xyz = gs[:, :, :3]

        # Forward deterministic (μ)
        plane_features = self.gs_model.pointnet.get_plane_features(gs)
        original_features = torch.cat(plane_features, dim=1)
        mu, logvar = self.vae_model.encode(original_features)
        recons = self.vae_model.decode(mu)

        recon_loss = F.mse_loss(recons, original_features)

        # Heads
        pred_color, pred_scale, pred_rot = self.gs_model.forward_with_plane_features(recons, gaussian_xyz)

        pred_scale = pred_scale.squeeze()[:, :, 0:3]
        gt_scale = gs.squeeze()[:, :, 4:7]
        scale_loss = F.l1_loss(pred_scale, gt_scale, reduction='none')
        scale_loss = reduce(scale_loss, 'b ... -> b (...)', 'mean').mean()

        pred_rot = pred_rot.squeeze()[:, :, 0:4]
        gt_rot = gs.squeeze()[:, :, 7:11]
        rotation_loss = calc_rotation_loss(pred_rot, gt_rot)

        pred_color = pred_color.squeeze()[:, :, 0:3]
        gt_color = gs.squeeze()[:, :, 11:14]
        color_loss = F.l1_loss(pred_color, gt_color, reduction='none')
        color_loss = reduce(color_loss, 'b ... -> b (...)', 'mean').mean()

        # Accumulate
        self.test_scale_loss += scale_loss.item()
        self.test_rotation_loss += rotation_loss.item()
        self.test_color_loss += color_loss.item()
        self.test_recon_loss += recon_loss.item()
        self.test_num_batches += 1

        # Optional: export generated GS (disabled by default)
        if self.specs.get('generate', 0) and batch_idx in (0, 1, 2):
            save_path = self.specs.get("save_path")
            idx = batch_idx * B
            for i in range(min(B, 4)):
                predict = gs[i].detach().cpu().clone()
                predict[:, 11:14] = pred_color[i, :, :]
                predict[:, 4:7]   = pred_scale[i, :, 0:3]
                predict[:, 7:11]  = F.normalize(pred_rot[i, :, 0:4], dim=-1)

                denormed_gs = denorm_gs(predict)
                out_path = os.path.join(save_path, f"generate/gaussian_{idx+i}_{denormed_gs.shape[0]}.ply")
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                store(denormed_gs.numpy(), out_path)

    # -------------------------
    # Diffusion steps
    # -------------------------
    def _train_diffusion(self, x):
        self.train()
        # unconditional
        cond = None
        latent = x['embedding']  # [B, D]

        loss, loss_100, loss_1000, _, __ = self.diffusion_model.diffusion_model_from_latent(latent, cond=cond)

        B = latent.shape[0]
        self.log("diff_loss", loss, batch_size=B)
        self.log("diff_100_loss", loss_100, on_epoch=True, batch_size=B)
        self.log("diff_1000_loss", loss_1000, on_epoch=True, batch_size=B)
        return loss

    def _val_diffusion(self, x):
        self.eval()
        with torch.no_grad():
            cond = None
            latent = x['embedding']  # [B, D]
            loss, loss_100, loss_1000, _, __ = self.diffusion_model.diffusion_model_from_latent(latent, cond=cond)

        B = latent.shape[0]
        self.log("val-diff_loss", loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True, batch_size=B)
        self.log("val-diff_100_loss", loss_100, on_step=False, on_epoch=True, sync_dist=True, batch_size=B)
        self.log("val-diff_1000_loss", loss_1000, on_step=False, on_epoch=True, sync_dist=True, batch_size=B)
        return loss
