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
    def __init__(self, specs, steps_per_epoch=-1, bs=32):
        super().__init__()
        self.specs = specs
        self.steps_per_epoch = steps_per_epoch
        self.bs = bs
        
        self.task = specs['training_task']

        # Initialize test accumulation variables
        self.test_scale_loss = 0.0
        self.test_rotation_loss = 0.0
        self.test_color_loss = 0.0
        self.test_recon_loss = 0.0
        self.test_total_vae_loss = 0.0
        self.test_kl_loss = 0.0
        self.test_kl_weighted = 0.0
        self.test_num_batches = 0
        
        if self.task in ('combined', 'modulation'):
            self.gs_model = GsModel(specs=specs)

            gs_model_pth = os.path.join(self.specs.get("gs_model_pth_path"), "gs_model.pth")
            self.gs_model.load_state_dict(torch.load(gs_model_pth, map_location='cpu'))
            print(f"Loaded gs_model weights from {gs_model_pth}")

            # Freeze all parameters first
            for param in self.gs_model.parameters():
                param.requires_grad = False
            
            # # Unfreeze only rotation_model
            # for param in self.gs_model.rotation_model.parameters():
            #     param.requires_grad = True
            
            # # Optional: Set to eval() for frozen parts (if needed)
            # self.gs_model.eval()  # affects dropout/batchnorm
            # self.gs_model.rotation_model.train()  # ensure rotation_model is in train mode

            # Verify
            all_frozen = all(not param.requires_grad for param in self.gs_model.parameters())
            print(f"All parameters frozen: {all_frozen}")
            
            feature_dim = specs["GSModelSpecs"]["latent_dim"]
            modulation_dim = feature_dim*3
            latent_std = specs.get("latent_std", 1.0)
            hidden_dims = [modulation_dim, modulation_dim, modulation_dim, modulation_dim, modulation_dim]
            dropout = specs.get("dropout", 0.0)
            self.vae_model = BetaVAE(in_channels=feature_dim*3, latent_dim=modulation_dim, hidden_dims=hidden_dims, kl_std=latent_std, dropout=dropout)

        if self.task in ('combined', 'diffusion'):
            self.diffusion_model = DiffusionModel(model=DiffusionNet(**specs["diffusion_model_specs"]), **specs["diffusion_specs"]) 

    def training_step(self, x, idx):
        if self.task == 'modulation':
            return self.shared_step(x, idx, stage="train")
        elif self.task == 'diffusion':
            return self.train_diffusion(x)

    def validation_step(self, x, idx):
        if self.task == 'modulation':
            return self.shared_step(x, idx, stage="val")
        elif self.task == 'diffusion':
            return self.val_diffusion(x)
            
    def test_step(self, x, idx):
        if self.task == 'modulation':
            return self.my_test_modulation(x, idx)

    def get_kld_weight(self, current_epoch):
        max_kld = self.specs.get('max_kld_weight', 1e-1)
        midpoint = self.specs.get('kld_warmup_epochs', 50)  # acts as sigmoid center
        steepness = self.specs.get('kld_steepness', 0.05)  # you can tune this
    
        # Logistic annealing
        kld_weight = float(max_kld / (1 + np.exp(-steepness * (current_epoch - midpoint))))
        return kld_weight

    def configure_optimizers(self):
        if self.task == 'modulation':
            # Create the optimizer
            weight_decay = self.specs.get("weight_decay",0.05)
            optimizer = torch.optim.AdamW(self.parameters(), lr=self.specs['lr'], weight_decay=weight_decay)
            vae_lr = self.specs.get("lr", 3e-5)
            
            total_steps = self.trainer.max_epochs * self.steps_per_epoch
            
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=vae_lr,
                total_steps=total_steps,
                pct_start=0.05,
                anneal_strategy="cos",
                div_factor=5.0,
                final_div_factor=10.0
            )
            
            return [optimizer], [{
                'scheduler': scheduler,
                'interval': 'step',
                'name': 'lr_vae' 
            }]

        elif self.task == 'diffusion':
            optimizer = torch.optim.Adam(self.parameters(), lr=self.specs['diff_lr'])
            total_steps = self.trainer.max_epochs * self.steps_per_epoch
            scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=self.specs['diff_lr'], total_steps=total_steps)
            
            return [optimizer], [{
                'scheduler': scheduler,
                'interval': 'step',
                'name': 'diff_lr' 
            }]
            
        # elif self.task == 'diffusion':
        #     optimizer = torch.optim.Adam(self.parameters(), lr=self.specs['diff_lr'])

        #     return {
        #         "optimizer": optimizer,
        #         "name": 'diff_lr'
        #     }

        else: return False
            
    def on_train_end(self):
        if self.task == 'modulation':
            save_path = os.path.join(self.specs['save_path'], f'vae_model.pth')
            torch.save(self.vae_model.state_dict(), save_path)

    def on_train_epoch_end(self):
        if self.task == 'modulation':
            if (self.current_epoch + 1) % 100 == 0:
                save_path = os.path.join(self.specs['save_path'], f'vae_model_epoch_{self.current_epoch}.pth')
                torch.save(self.vae_model.state_dict(), save_path)
                   
    def on_test_epoch_end(self):
        # Calculate averages
        avg_scale_loss = self.test_scale_loss / self.test_num_batches
        avg_rotation_loss = self.test_rotation_loss / self.test_num_batches
        avg_color_loss = self.test_color_loss / self.test_num_batches
        avg_total_vae_loss = self.test_total_vae_loss / self.test_num_batches
        avg_recon_loss = self.test_recon_loss / self.test_num_batches
        avg_kl_loss = self.test_kl_loss / self.test_num_batches
        avg_kl_weighted = self.test_kl_weighted / self.test_num_batches
        
        # log these averages
        self.log('avg_scale_loss', avg_scale_loss)
        self.log('avg_rotation_loss', avg_rotation_loss)
        self.log('avg_color_loss', avg_color_loss)
        self.log('avg_recon_loss', avg_recon_loss)
        self.log('avg_total_vae_loss', avg_total_vae_loss)
        self.log('avg_kl_loss', avg_kl_loss)
        self.log('avg_kl_weighted', avg_kl_weighted)
        
        # Reset accumulators for next test run
        self.test_scale_loss = 0.0
        self.test_rotation_loss = 0.0
        self.test_color_loss = 0.0
        self.test_recon_loss = 0.0
        self.test_total_vae_loss = 0.0
        self.test_kl_loss = 0.0
        self.test_kl_weighted = 0.0
        self.test_num_batches = 0

    # def on_validation_epoch_end(self):
    #     if self.task == "diffusion":
    #         # draw a few unconditional samples from diffusion
    #         with torch.no_grad():
    #             samp = self.diffusion_model.generate_unconditional(num_samples=4)  # shape [4, D]

    #         mean = samp.mean().item()
    #         std  = samp.std().item()

    #         print(f"[Epoch {self.current_epoch}] sample min: {samp.min().item():.3f}, max: {samp.max().item():.3f}, mean: {mean:.3f}, std: {std:.3f}")
        

    #-----------different training steps for sdf modulation, diffusion, combined----------
    def shared_step(self, x, batch_idx, stage="train"):
        gs = x['gs']
        gaussian_xyz = gs[:,:,:3]

        # get plane features
        plane_features = self.gs_model.pointnet.get_plane_features(gs) # plane features ((256, 64, 64), (256, 64, 64), (256, 64, 64))
        original_features = torch.cat(plane_features, dim=1) # original features shape ->  (768, 64, 64)
        
        out = self.vae_model(original_features)
        # out[0] : decoded latent vector -> reconstructed_plane_feature 
        # out[1] : data
        # out[2] : mu
        # out[3] : logvar
        # out[4] : latent vector
        reconstructed_plane_feature, data, mu, logvar, latent = out[0], out[1], out[2], out[3], out[4]
        kld_weight = self.get_kld_weight(self.current_epoch)
        total_vae_loss, recon_loss, kl_loss, kl_weighted = self.vae_model.loss_function(*out, M_N=kld_weight)
       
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
        
        # loss = color_loss + scale_loss + rotation_loss + total_vae_loss
        # loss = color_loss + scale_loss + rotation_loss 
        # loss = scale_loss + rotation_loss 
        # loss = rotation_loss
        loss = total_vae_loss + self.specs['λ_color'] * color_loss + self.specs['λ_scale'] * scale_loss + self.specs['λ_rotation'] * rotation_loss
    
        if batch_idx % self.steps_per_epoch == 0 and stage=="train":
            print("\n")
            
            print("GT color stats: min {:.3f}, max {:.3f}, mean {:.3f}".format(
            gt_color.min().item(), gt_color.max().item(), gt_color.mean().item()))
            print(f"[batch_idx {batch_idx}] Pred color min: {pred_color.min():.3f}, max: {pred_color.max():.3f}, mean: {pred_color.mean():.3f}")
            print(f"COLOR LOSS: {color_loss:.6f} normalized COLOR LOSS {color_loss*self.specs['λ_color']:.6f}")

            print("GT rotation stats: min {:.3f}, max {:.3f}, mean {:.3f}, std {:.3f}".format(
            gt_rot.min().item(), gt_rot.max().item(), gt_rot.mean().item(), gt_rot.std().item()))
            print(f"[batch_idx {batch_idx}] Pred rotation min: {pred_rot.min():.3f}, max: {pred_rot.max():.3f}, mean: {pred_rot.mean():.3f}, std: {pred_rot.std():.3f}")
            print(f"ROTATION LOSS: {rotation_loss:.6f} normalized ROTATION LOSS {(rotation_loss * self.specs['λ_rotation']):.6f}")


            print("GT scale stats: min {:.3f}, max {:.3f}, mean {:.3f}".format(
            gt_scale.min().item(), gt_scale.max().item(), gt_scale.mean().item()))
            print(f"[batch_idx {batch_idx}] Pred scale min: {pred_scale.min():.3f}, max: {pred_scale.max():.3f}, mean: {pred_scale.mean():.3f}")
            print(f"SCALE LOSS: {scale_loss:.6f} normalized SCALE LOSS {(scale_loss * self.specs['λ_scale']):.6f}")

            print("\n")

            print("LATENT stats: min {:.3f}, max {:.3f}, mean {:.3f}, std {:.3f}".format(
            latent.min().item(), latent.max().item(), latent.mean().item(), latent.std()))
                
            print("FEATURES stats: min {:.3f}, max {:.3f}, mean {:.3f}, std {:.3f}".format(
            original_features.min().item(), original_features.max().item(), original_features.mean().item(), original_features.std().item()))
            print(f"[batch_idx {batch_idx}] Recon features min: {reconstructed_plane_feature.min():.3f}, max: {reconstructed_plane_feature.max():.3f}, mean: {reconstructed_plane_feature.mean():.3f}, std: {reconstructed_plane_feature.std():.3f}")
    
            print(f"VAE LOSS: {total_vae_loss}")
            print(f"RECON VAE LOSS: {recon_loss}")
            print(f"KL WEIGHTED VAE LOSS: {kl_weighted}")
            print(f"TOTAL VAE LOSS: {loss}")
            
            print("\n")

        # Log
        if stage == "train":
            self.log("loss", loss, batch_size=4)
            self.log("scale", scale_loss, batch_size=4)
            self.log("rotation", rotation_loss, batch_size=4)
            self.log("color", color_loss, batch_size=4)
            self.log("vae", total_vae_loss, batch_size=4)
            self.log("recon_loss", recon_loss, batch_size=4)
            self.log("kl_weighted", kl_weighted, batch_size=4)
            self.log('kld_weight', kld_weight, batch_size=4)
            # self.log("mu_mean", mu.mean(), batch_size=4)
            # self.log("logvar_mean", logvar.mean(), batch_size=4)
            self.log("latent_norm_mean", latent.norm(dim=1).mean(), batch_size=4) # 27.7
            self.log("latent_norm_std", latent.norm(dim=1).std(), batch_size=4)  # 0.7
        
        elif stage == "val":
            self.log("val-loss", loss, batch_size=4)
            self.log("val-scale", scale_loss, batch_size=4)
            self.log("val-rotation", rotation_loss, batch_size=4)
            self.log("val-color", color_loss, batch_size=4)
            self.log("val-vae", total_vae_loss, batch_size=4)
            self.log("val-recon_loss", recon_loss, batch_size=4)
            self.log("val-kl_weighted", kl_weighted, batch_size=4)
            # self.log("val-mu_mean", mu.mean(), batch_size=4)
            # self.log("val-mu_std", mu.std(), batch_size=4)
            # self.log("val-logvar_mean", logvar.mean(), batch_size=4)
            self.log("val-latent_norm_mean", latent.norm(dim=1).mean(), batch_size=4)
            self.log("val-latent_norm_std", latent.norm(dim=1).std(), batch_size=4)
        
        return loss     
   
        
    def my_test_modulation(self, x, batch_idx):
        gs = x['gs']                     # (B, N, 14)
        gaussian_xyz = gs[:, :, :3]       # normalized positions
       
        
        # === Forward ===
        plane_features = self.gs_model.pointnet.get_plane_features(gs)
        original_features = torch.cat(plane_features, dim=1)
        
        out = self.vae_model(original_features)
        # out[0] : decoded latent vector -> reconstructed_plane_feature 
        # out[1] : data
        # out[2] : mu
        # out[3] : logvar
        # out[4] : latent vector
        reconstructed_plane_feature, latent = out[0], out[-1]
        
        total_vae_loss, recon_loss, kl_loss, kl_weighted = self.vae_model.loss_function(*out, M_N=self.specs["max_kld_weight"] )
        
        # Predict SH (only 3 components used)
        pred_color, pred_scale, pred_rot = self.gs_model.forward_with_plane_features(reconstructed_plane_feature, gaussian_xyz)

        # pred_gs = self.gs_model.forward_with_plane_features(reconstructed_plane_feature, gaussian_xyz)
        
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

        # Accumulate losses
        self.test_scale_loss += scale_loss.item()
        self.test_rotation_loss += rotation_loss.item()
        self.test_color_loss += color_loss.item()
        self.test_recon_loss += recon_loss.item()
        self.test_total_vae_loss += total_vae_loss.item()
        self.test_kl_loss += kl_loss.item()
        self.test_kl_weighted += kl_weighted.item()
        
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
                
                # path = os.path.join(save_path, f"generate/colored_gaussian_{idx}_{denormed_gs.shape[0]}_{int(threshold_deg)}.ply")
                path = os.path.join(save_path, f"generate/gaussian_{idx}_{denormed_gs.shape[0]}.ply")
                store(denormed_gs.numpy(), path)
                idx+=1
   
    def train_diffusion(self, x):

        self.train()

        # context = x['context'] # (B, 1024, 3) or False if unconditional 
        context = False
        latent = x['latent'] # (B, D)

        # unconditional training if cond is None 
        cond = context if self.specs['diffusion_model_specs']['cond'] else None 

        # diff_100 and 1000 loss refers to the losses when t<100 and 100<t<1000, respectively 
        # typically diff_100 approaches 0 while diff_1000 can still be relatively high
        # visualizing loss curves can help with debugging if training is unstable
        diff_loss, diff_100_loss, diff_1000_loss, _, __ = self.diffusion_model.diffusion_model_from_latent(latent, cond=cond)

        self.log("diff_loss", diff_loss, batch_size=self.bs)
        self.log("diff_100_loss", diff_100_loss, on_epoch=True, batch_size=self.bs)
        self.log("diff_1000_loss", diff_1000_loss, on_epoch=True, batch_size=self.bs)

        # loss_dict =  {
        #                 "total": diff_loss,
        #                 "diff100": diff_100_loss, # note that this can appear as nan when the training batch does not have sampled timesteps < 100
        #                 "diff1000": diff_1000_loss
        #             }

        # self.log_dict(loss_dict, prog_bar=True, enable_graph=False)
        return diff_loss

    def val_diffusion(self, x):

        self.eval()
        with torch.no_grad():
            # context = x['context']  # if you ever pass it in
            context = False
            latent = x['latent']  # (B, D)
    
            cond = context if self.specs['diffusion_model_specs']['cond'] else None
    
            diff_loss, diff_100_loss, diff_1000_loss, _, __ = \
                self.diffusion_model.diffusion_model_from_latent(latent, cond=cond)
    
        # Log as validation metrics; aggregated over the epoch
        self.log("val-diff_loss", diff_loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True, batch_size=self.bs)
        self.log("val-diff_100_loss", diff_100_loss, on_step=False, on_epoch=True, sync_dist=True, batch_size=self.bs)
        self.log("val-diff_1000_loss", diff_1000_loss, on_step=False, on_epoch=True, sync_dist=True, batch_size=self.bs)
    
        # Return a scalar so EarlyStopping/ModelCheckpoint can monitor "val/diff_loss"
        return diff_loss
