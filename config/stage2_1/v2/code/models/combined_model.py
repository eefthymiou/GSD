import torch
import torch.utils.data 
from torch.nn import functional as F
import pytorch_lightning as pl
import time
# add paths in model/__init__.py for new models
from models import * 

# for generation
# import sys
# import os    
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

    # Create mask for non-zero targets
    mask = (q2.abs().sum(dim=-1) > 1e-6)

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
    def __init__(self, specs, steps_per_epoch=0):
        super().__init__()
        self.specs = specs
        self.steps_per_epoch = steps_per_epoch
        
        self.task = specs['training_task']

        # Initialize test accumulation variables
        self.test_scale_loss = 0.0
        self.test_rotation_loss = 0.0
        self.test_color_loss = 0.0
        self.test_num_batches = 0

        self.gs_model = GsModel(specs=specs)

        feature_dim = specs["GSModelSpecs"]["latent_dim"]
        modulation_dim = feature_dim*3
        latent_std = specs.get("latent_std", 0.25)
        hidden_dims = [modulation_dim, modulation_dim, modulation_dim, modulation_dim, modulation_dim]
        # self.vae_model = BetaVAE(in_channels=feature_dim*3, latent_dim=modulation_dim, hidden_dims=hidden_dims, kl_std=latent_std)se
        
    def training_step(self, x, idx):
        return self.shared_step(x, idx, stage="train")

    def validation_step(self, x, idx):
        return self.shared_step(x, idx, stage="val")
            
    def test_step(self, x, idx):
        return self.my_test_modulation(x, idx)

    def configure_optimizers(self):
        # Create the optimizer
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.specs['lr'], weight_decay=0.05)
        # optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        
        # Create a dummy scheduler (we will update `total_steps` later)
        total_steps = self.trainer.max_epochs * self.steps_per_epoch
        self.lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=self.specs['lr'], total_steps=total_steps)

        # Return optimizer and scheduler (scheduler will be updated in `on_fit_start`)
        return [optimizer], [{'scheduler': self.lr_scheduler, 'interval': 'step'}]

    def on_train_end(self):
        save_path = os.path.join(self.specs['gs_model_pth_path'], f'gs_model.pth')
        torch.save(self.gs_model.state_dict(), save_path)

    def on_test_epoch_end(self):
        # Calculate averages
        avg_scale_loss = self.test_scale_loss / self.test_num_batches
        avg_rotation_loss = self.test_rotation_loss / self.test_num_batches
        avg_color_loss = self.test_color_loss / self.test_num_batches
        
        # log these averages
        self.log('avg_scale_loss', avg_scale_loss)
        self.log('avg_rotation_loss', avg_rotation_loss)
        self.log('avg_color_loss', avg_color_loss)
        
        # Reset accumulators for next test run
        self.test_scale_loss = 0.0
        self.test_rotation_loss = 0.0
        self.test_color_loss = 0.0
        self.test_num_batches = 0
    
    #-----------different training steps for sdf modulation, diffusion, combined----------
    def shared_step(self, x, batch_idx, stage="train"):
        gs = x['gs']
        gaussian_xyz = gs[:,:,:3]

        # get plane features
        plane_features = self.gs_model.pointnet.get_plane_features(gs) # plane features ((256, 64, 64), 256, 64, 64), 256, 64, 64))
        original_features = torch.cat(plane_features, dim=1) # original features shape -> batch, 768, 64, 64
        
        # reconstructed_plane_feature = original_features
        # out = self.vae_model(original_features)
        # out[0] : decoded latent vector -> reconstructed_plane_feature 
        # out[1] : data
        # out[2] : mu
        # out[3] : logvar
        # out[4] : latent vector
        # reconstructed_plane_feature, latent = out[0], out[-1]
        
        reconstructed_plane_feature = original_features
            
        pred_color, pred_scale, pred_rot = self.gs_model.forward_with_plane_features(reconstructed_plane_feature, gaussian_xyz)
        
        pred_scale = pred_scale.squeeze()[:,:,0:3]
        gt_scale = gs.squeeze()[:,:,4:7]
        scale_loss = F.l1_loss(pred_scale, gt_scale, reduction='none')
        scale_loss = reduce(scale_loss, 'b ... -> b (...)', 'mean').mean()
        
        pred_rot = pred_rot.squeeze()[:,:,0:4]
        gt_rot = gs.squeeze()[:,:,7:11]        
        rotation_loss = calc_rotation_loss(pred_rot, gt_rot)
        
        pred_color = pred_color.squeeze()[:,:,0:3]
        gt_color = gs.squeeze()[:,:,11:14]
        color_loss = F.l1_loss(pred_color, gt_color, reduction='none')
        color_loss = reduce(color_loss, 'b ... -> b (...)', 'mean').mean()

        scale_loss = self.specs['scale_weight_loss']*scale_loss
        rotation_loss = self.specs['rotation_weight_loss']*rotation_loss
        color_loss = self.specs['color_weight_loss']*color_loss
        
        # loss = color_loss + scale_loss + rotation_loss + vae_loss
        loss = color_loss + scale_loss + rotation_loss 
        # loss = scale_loss + rotation_loss 
        # loss = rotation_loss

    
        if batch_idx % self.steps_per_epoch == 0 and stage=="train":
            print("GT color stats: min {:.3f}, max {:.3f}, mean {:.3f}".format(
            gt_color.min().item(), gt_color.max().item(), gt_color.mean().item()))
            print(f"[batch_idx {batch_idx}] Pred color min: {pred_color.min():.3f}, max: {pred_color.max():.3f}, mean: {pred_color.mean():.3f}")
            print(f"COLOR LOSS: {color_loss}")

            print("GT rotation stats: min {:.3f}, max {:.3f}, mean {:.3f}, std {:.3f}".format(
            gt_rot.min().item(), gt_rot.max().item(), gt_rot.mean().item(), gt_rot.std().item()))
            print(f"[batch_idx {batch_idx}] Pred rotation min: {pred_rot.min():.3f}, max: {pred_rot.max():.3f}, mean: {pred_rot.mean():.3f}, std: {pred_rot.std():.3f}")
            print(f"ROTATION LOSS: {rotation_loss:.6f}")

            print("GT scale stats: min {:.3f}, max {:.3f}, mean {:.3f}".format(
            gt_scale.min().item(), gt_scale.max().item(), gt_scale.mean().item()))
            print(f"[batch_idx {batch_idx}] Pred scale min: {pred_scale.min():.3f}, max: {pred_scale.max():.3f}, mean: {pred_scale.mean():.3f}")
            print(f"SCALE LOSS: {scale_loss}")

            print("\n")

        # Log
        if stage == "train":
            self.log("loss", loss, batch_size=4)
            self.log("scale", scale_loss, batch_size=4)
            self.log("rotation", rotation_loss, batch_size=4)
            self.log("color", color_loss, batch_size=4)
        elif stage == "val":
            self.log("val-loss", loss, batch_size=4)
            self.log("val-scale", scale_loss, batch_size=4)
            self.log("val-rotation", rotation_loss, batch_size=4)
            self.log("val-color", color_loss, batch_size=4)
        
    
        return loss
        
    def my_test_modulation(self, x, batch_idx):
        gs = x['gs']                      # (B, N, 14)
        gaussian_xyz = gs[:, :, :3]       # normalized positions
       
        # === Forward ===
        plane_features = self.gs_model.pointnet.get_plane_features(gs)
        original_features = torch.cat(plane_features, dim=1)
        
        reconstructed_plane_feature = original_features
        # out = self.vae_model(original_features)
        # reconstructed_plane_feature, latent = out[0], out[-1]
        
        pred_color, pred_scale, pred_rot = self.gs_model.forward_with_plane_features(reconstructed_plane_feature, gaussian_xyz)

        pred_scale = pred_scale.squeeze()[:,:,0:3]
        gt_scale = gs.squeeze()[:,:,4:7]
        scale_loss = F.l1_loss(pred_scale, gt_scale, reduction='none')
        scale_loss = reduce(scale_loss, 'b ... -> b (...)', 'mean').mean()
        
        pred_rot = pred_rot.squeeze()[:,:,0:4]
        gt_rot = gs.squeeze()[:,:,7:11]
        # rotation_loss = quaternion_angle_error(pred_rot, gt_rot).mean()
        rotation_loss = calc_rotation_loss(pred_rot, gt_rot)
        
        pred_color = pred_color.squeeze()[:,:,0:3]
        gt_color = gs.squeeze()[:,:,11:14]
        color_loss = F.l1_loss(pred_color, gt_color, reduction='none')
        color_loss = reduce(color_loss, 'b ... -> b (...)', 'mean').mean()
        
        scale_loss = self.specs['scale_weight_loss']*scale_loss
        rotation_loss = self.specs['rotation_weight_loss']*rotation_loss
        color_loss = self.specs['color_weight_loss']*color_loss
        
        # Accumulate losses
        self.test_scale_loss += scale_loss.item()
        self.test_rotation_loss += rotation_loss.item()
        self.test_color_loss += color_loss.item()
        self.test_num_batches += 1
  
        # === GENERATE ===
        save_path = self.specs.get("save_path")
        if self.specs['generate'] and (batch_idx == 0 or batch_idx == 1 or batch_idx == 2):
            idx = batch_idx*4
            for i in range(4):
                # Compute per-centroid quaternion error (angle error in degrees)
                # with torch.no_grad():
                #     per_centroid_loss = quaternion_angle_error(
                #         F.normalize(pred_rot[i, :, 0:4], dim=-1),
                #         F.normalize(gt_rot[i, :, 0:4], dim=-1)
                #     ).detach().cpu()  # (N,)
                
                # # === Threshold and assign color ===
                # threshold_deg = 90.0  # degrees
                # high_error_mask = per_centroid_loss > threshold_deg
                
                # # Green for low error, Red for high error
                # colors = torch.zeros((per_centroid_loss.shape[0], 3))  # (N, 3)
                # colors[~high_error_mask] = torch.tensor([0.0, 1.0, 0.0])  # Green
                # colors[high_error_mask] = torch.tensor([1.0, 0.0, 0.0])   # Red
                
                # # === Insert into GS ===
                # predict = gs[i].detach().cpu().clone()  # (N, 14)
                # predict[:, 11:14] = colors
                # predict[:, 7:11] = F.normalize(pred_rot[i, :, 0:4], dim=-1)
                
                # # Insert color into GS
                # predict = gs[i].detach().cpu().clone()  # (N, 14)
                # predict[:, 11:14] = colors  # Assign new color
                # predict[:, 7:11] = F.normalize(pred_rot[i, :, 0:4], dim=-1)  # Predicted rotation

                # # Insert scale into GS
                # predict[:, 4:7] = 0.01  # default small scale
                # predict[high_error_mask, 4:7] = 0.05  # scale up for visibility

                # predict[:, 4:7] = 0.01  # default small scale
                # predict[high_error_mask, 4:7] = 0.05  # scale up for visibility
                
                # Denormalize and store
                # Clone original GS for reuse
                predict = gs[i].detach().cpu().clone()  # (N, 14)
                predict[:, 11:14] = pred_color[i,:,:] # color
                predict[:, 4:7] = pred_scale[i,:,0:3] # scale
                predict[:, 7:11] = F.normalize(pred_rot[i,:,0:4], dim=-1) # rotation
                
                denormed_gs = denorm_gs(predict)
                
                print("store")
                # save_path = "/home/ubuntu/GSD/"
                # path = os.path.join(save_path, f"generate/colored_gaussian_{idx}_{denormed_gs.shape[0]}_{int(threshold_deg)}.ply")
                path = os.path.join(save_path, f"generate/gaussian_{idx}_{denormed_gs.shape[0]}.ply")
                store(denormed_gs.numpy(), path)
                idx+=1