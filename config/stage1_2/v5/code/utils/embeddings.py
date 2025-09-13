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
    emb_root: str,                       # root of embeddings
    synset_id: str,                      # e.g. "03001627"
    mu_mean_global: torch.Tensor,        # per-dim mean [D]
    mu_std_global: torch.Tensor,         # per-dim std  [D]
    model,
    embed_type: str = "global_emb",
    save_raw_mu: bool = False,
    eps: float = 1e-6,
):
    """
    Saves standardized μ embeddings to:
      emb_root/<synset_id>/<split_name>/<synset_id>-<uid>/pooled_emb_0.pt
    Also copies μ stats to:
      emb_root/<synset_id>/latent_mu_stats.pt

    Assumes `batch['name']` contains either "<synset>-<uid>" or "<uid>".
    """
    device = next(model.vae_model.parameters()).device
    vae = model.vae_model
    vae.eval()

    # --- Per-synset base dir and split dir ---
    syn_dir   = os.path.join(emb_root, synset_id)
    split_dir = os.path.join(syn_dir, split_name)
    os.makedirs(split_dir, exist_ok=True)

    # --- Copy stats into this synset folder for convenience ---
    stats_path = os.path.join(syn_dir, "latent_mu_stats.pt")
    if not os.path.isfile(stats_path):
        torch.save(
            {
                "mu_global_mean": mu_mean_global.detach().cpu(),
                "mu_global_std":  mu_std_global.detach().cpu(),
            },
            stats_path,
        )

    # Running stats (raw μ and standardized μ) just for reporting
    count = 0
    running_mean = None
    running_M2 = None

    std_count = 0
    std_running_mean = None
    std_running_M2 = None

    # Make 1xD CPU tensors for clean broadcasting
    mu_mean_g = mu_mean_global.detach().cpu().view(1, -1)
    mu_std_g  = mu_std_global.detach().cpu().view(1, -1)

    for batch in tqdm(dataloader, desc=f"Encoding & saving ({split_name}/{synset_id})"):
        gs    = batch["gs"].to(device, non_blocking=True)
        names = batch["name"]  # list of strings; each is "<synset>-<uid>" or "<uid>"

        # Encode μ
        plane_features    = model.gs_model.pointnet.get_plane_features(gs)
        original_features = torch.cat(plane_features, dim=1)
        mu, _             = vae.encode(original_features)   # [B, D]
        mu_cpu            = mu.detach().cpu()

        # ---- raw μ running stats ----
        b = mu_cpu.shape[0]
        count_new   = count + b
        batch_mean  = mu_cpu.mean(dim=0)
        batch_var   = mu_cpu.var(dim=0, unbiased=False)

        if running_mean is None:
            running_mean = batch_mean.clone()
            running_M2   = batch_var * b
            count        = b
        else:
            delta        = batch_mean - running_mean
            running_mean = running_mean + delta * (b / count_new)
            running_M2   = running_M2 + batch_var * b + (delta**2) * (count * b / count_new)
            count        = count_new

        # ---- standardize with GLOBAL train stats ----
        mu_std_batch = (mu_cpu - mu_mean_g) / (mu_std_g + eps)  # [B, D]

        # ---- standardized running stats ----
        std_b          = mu_std_batch.shape[0]
        std_count_new  = std_count + std_b
        std_batch_mean = mu_std_batch.mean(dim=0)
        std_batch_var  = mu_std_batch.var(dim=0, unbiased=False)

        if std_running_mean is None:
            std_running_mean = std_batch_mean.clone()
            std_running_M2   = std_batch_var * std_b
            std_count        = std_b
        else:
            delta             = std_batch_mean - std_running_mean
            std_running_mean  = std_running_mean + delta * (std_b / std_count_new)
            std_running_M2    = std_running_M2 + std_batch_var * std_b + (delta**2) * (std_count * std_b / std_count_new)
            std_count         = std_count_new

        # ---- save per-item embedding ----
        for i in range(mu_std_batch.shape[0]):
            name = names[i]
            # Accept either "<synset>-<uid>" or "<uid>"
            uid = name.split("-", 1)[-1]  # keeps name if no dash
            obj_dir = os.path.join(split_dir, f"{synset_id}-{uid}")
            os.makedirs(obj_dir, exist_ok=True)

            if embed_type == "global_emb":
                torch.save(mu_std_batch[i], os.path.join(obj_dir, "pooled_emb_0.pt"))
                if save_raw_mu:
                    torch.save(mu_cpu[i], os.path.join(obj_dir, "pooled_emb_0_raw_mu.pt"))
            elif embed_type == "patch_embs":
                num_patches = 16
                D = mu_std_batch.shape[1]
                assert D % num_patches == 0, "latent_dim must be divisible by num_patches"
                patches      = mu_std_batch[i].view(num_patches, D // num_patches)
                for j in range(num_patches):
                    torch.save(patches[j], os.path.join(obj_dir, f"patch_embs_{j}.pt"))
                if save_raw_mu:
                    raw_patches = mu_cpu[i].view(num_patches, D // num_patches)
                    for j in range(num_patches):
                        torch.save(raw_patches[j], os.path.join(obj_dir, f"patch_embs_raw_mu_{j}.pt"))
            else:
                raise ValueError(f"Unknown embed_type: {embed_type}")

    # ---- finalize summaries ----
    eps_t      = torch.tensor(eps)
    raw_mu_var = running_M2 / max(count, 1)
    raw_mu_std = (raw_mu_var + eps_t).sqrt()

    std_mu_var = std_running_M2 / max(std_count, 1)
    std_mu_std = (std_mu_var + eps_t).sqrt()

    summary = {
        f"{split_name}_raw_mu_mean_mean": float(running_mean.mean()),
        f"{split_name}_raw_mu_std_mean":  float(raw_mu_std.mean()),
        f"{split_name}_std_mu_mean_mean": float(std_running_mean.mean()),
        f"{split_name}_std_mu_std_mean":  float(std_mu_std.mean()),
        f"{split_name}_count":            int(count),
    }
    return summary

@torch.no_grad()
def decode_ldm_embeddings(z_std, vae, stats_path, eps=1e-6, jitter_tau=0.0, device=None):
    """
    z_std: [B, D] standardized embeddings from the LDM (mean~0, std~1)
    vae:   your trained VAE model (only .decode is used)
    stats_path: path to latent_mu_stats.pt with keys ['mu_global_mean','mu_global_std']
    jitter_tau: optional tiny Gaussian noise before decoding (usually 0.0)
    """
    try:
        stats = torch.load(stats_path, weights_only=True)
    except TypeError:
        stats = torch.load(stats_path)

    mu_mean = stats["mu_global_mean"]  # [D]
    mu_std  = stats["mu_global_std"]   # [D]

    if device is None:
        device = next(vae.parameters()).device

    z_std = z_std.to(device).float()
    mu_mean = mu_mean.to(device).view(1, -1)
    mu_std  = mu_std.to(device).view(1, -1)

    # 1) Unstandardize back to the raw μ-space the decoder expects
    z_raw = z_std * (mu_std + eps) + mu_mean  # [B, D]

    # Optional tiny jitter to mimic training-time stochasticity (usually keep 0.0)
    if jitter_tau > 0:
        z_raw = z_raw + jitter_tau * torch.randn_like(z_raw)

    # 2) Decode to plane features
    vae.eval()
    planes = vae.decode(z_raw)  # e.g., [B, 768, 64, 64]

    # Quick stats
    print(f"z_std  stats: mean {z_std.mean():+.4f}, std {z_std.std():+.4f}")
    print(f"z_raw  stats: mean {z_raw.mean():+.4f}, std {z_raw.std():+.4f}")
    print(f"planes stats: mean {planes.mean():+.4f}, std {planes.std():+.4f}, "
          f"min {planes.min():+.3f}, max {planes.max():+.3f}")

    return planes, z_raw

