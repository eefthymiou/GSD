import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Dict, Tuple
import os 

@torch.no_grad()
def compute_mu_stats(
    dataloader: DataLoader,
    model,
    device: torch.device,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    """
    Single pass over dataloader to compute per-dim μ mean/std (Welford/Chan).
    Returns: (mu_mean [D], mu_std [D], total_items, latent_dim)
    """
    vae = model.vae_model
    vae.eval()

    n_total = 0
    mean = None
    M2 = None
    latent_dim = None

    for batch in tqdm(dataloader, desc="Pass 1/1 (train): computing μ mean/std"):
        gs = batch['gs'].to(device, non_blocking=True)

        # Encode to μ
        plane_features = model.gs_model.pointnet.get_plane_features(gs)
        original_features = torch.cat(plane_features, dim=1)
        mu, _ = vae.encode(original_features)        # [B, D]
        mu = mu.detach().cpu()

        if latent_dim is None:
            latent_dim = mu.shape[1]

        b = mu.shape[0]
        n_total_new = n_total + b

        batch_mean = mu.mean(dim=0)                  # [D]
        batch_var  = mu.var(dim=0, unbiased=False)   # [D]

        if mean is None:
            mean = batch_mean.clone()
            M2   = batch_var * b
            n_total = b
        else:
            delta = batch_mean - mean
            mean = mean + delta * (b / n_total_new)
            M2   = M2 + batch_var * b + (delta ** 2) * (n_total * b / n_total_new)
            n_total = n_total_new

    mu_mean = mean
    mu_var  = M2 / max(n_total, 1)
    mu_std  = (mu_var + eps).sqrt()

    return mu_mean, mu_std, n_total, latent_dim or 0

@torch.no_grad()
def encode_and_save_embeddings(
    dataloader,
    split_name: str,
    output_root: str,
    mu_mean_global: torch.Tensor,   # renamed
    mu_std_global: torch.Tensor,    # renamed
    model,
    embed_type: str = 'global_emb',
    save_raw_mu: bool = False,
    eps: float = 1e-6,
    synset_id_default: str = '03001627',
):
    device = next(model.vae_model.parameters()).device
    vae = model.vae_model
    vae.eval()

    out_dir = os.path.join(output_root, split_name)
    os.makedirs(out_dir, exist_ok=True)

    count = 0
    running_mean = None
    running_M2 = None

    std_count = 0
    std_running_mean = None
    std_running_M2 = None

    # Ensure global stats are 1xD CPU tensors (for clean broadcasting)
    mu_mean_g = mu_mean_global.detach().cpu().view(1, -1)
    mu_std_g  = mu_std_global.detach().cpu().view(1, -1)

    for batch in tqdm(dataloader, desc=f"Encoding & saving ({split_name})"):
        gs = batch['gs'].to(device, non_blocking=True)
        names = batch['name']

        # Encode μ
        plane_features = model.gs_model.pointnet.get_plane_features(gs)
        original_features = torch.cat(plane_features, dim=1)
        mu, _ = vae.encode(original_features)          # [B, D]

        mu_cpu = mu.detach().cpu()                     # [B, D]

        # -------- raw-μ running stats --------
        b = mu_cpu.shape[0]
        count_new = count + b
        batch_mean = mu_cpu.mean(dim=0)
        batch_var  = mu_cpu.var(dim=0, unbiased=False)

        if running_mean is None:
            running_mean = batch_mean.clone()
            running_M2   = batch_var * b
            count        = b
        else:
            delta = batch_mean - running_mean
            running_mean = running_mean + delta * (b / count_new)
            running_M2   = running_M2 + batch_var * b + (delta ** 2) * (count * b / count_new)
            count        = count_new

        # -------- standardize with GLOBAL stats (DON'T reuse the name mu_std) --------
        mu_std_batch = (mu_cpu - mu_mean_g) / (mu_std_g + eps)   # [B, D]

        # -------- standardized running stats --------
        std_b = mu_std_batch.shape[0]
        std_count_new = std_count + std_b
        std_batch_mean = mu_std_batch.mean(dim=0)
        std_batch_var  = mu_std_batch.var(dim=0, unbiased=False)

        if std_running_mean is None:
            std_running_mean = std_batch_mean.clone()
            std_running_M2   = std_batch_var * std_b
            std_count        = std_b
        else:
            delta = std_batch_mean - std_running_mean
            std_running_mean = std_running_mean + delta * (std_b / std_count_new)
            std_running_M2   = std_running_M2 + std_batch_var * std_b + (delta ** 2) * (std_count * std_b / std_count_new)
            std_count        = std_count_new

        # -------- save embeddings --------
        for i in range(mu_std_batch.shape[0]):
            uid = names[i]
            synset_id = synset_id_default

            category_dir = os.path.join(out_dir, synset_id)
            obj_dir = os.path.join(category_dir, uid)
            os.makedirs(obj_dir, exist_ok=True)

            if embed_type == 'global_emb':
                torch.save(mu_std_batch[i], os.path.join(obj_dir, 'pooled_emb_0.pt'))
                if save_raw_mu:
                    torch.save(mu_cpu[i], os.path.join(obj_dir, 'pooled_emb_0_raw_mu.pt'))
            elif embed_type == 'patch_embs':
                num_patches = 16
                D = mu_std_batch.shape[1]
                assert D % num_patches == 0
                patches = mu_std_batch[i].view(num_patches, D // num_patches)
                for j in range(num_patches):
                    torch.save(patches[j], os.path.join(obj_dir, f'patch_embs_{j}.pt'))
                if save_raw_mu:
                    raw_patches = mu_cpu[i].view(num_patches, D // num_patches)
                    for j in range(num_patches):
                        torch.save(raw_patches[j], os.path.join(obj_dir, f'patch_embs_raw_mu_{j}.pt'))
            else:
                raise ValueError(f"Unknown embed_type: {embed_type}")

    # finalize stats
    eps_t = torch.tensor(eps)
    raw_mu_mean = running_mean
    raw_mu_var  = running_M2 / max(count, 1)
    raw_mu_std  = (raw_mu_var + eps_t).sqrt()

    std_mu_mean = std_running_mean
    std_mu_var  = std_running_M2 / max(std_count, 1)
    std_mu_std  = (std_mu_var + eps_t).sqrt()

    summary = {
        f"{split_name}_raw_mu_mean_mean": float(raw_mu_mean.mean()),
        f"{split_name}_raw_mu_std_mean": float(raw_mu_std.mean()),
        f"{split_name}_std_mu_mean_mean": float(std_mu_mean.mean()),
        f"{split_name}_std_mu_std_mean": float(std_mu_std.mean()),
        f"{split_name}_count": int(count),
    }
    return summary